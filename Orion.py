import base64
import io
import json
import os
import threading
import time
import uuid
import webbrowser
import queue
from datetime import datetime

from flask import Flask, Response, request, stream_with_context, send_from_directory
from PIL import Image
import torch

torch.set_num_threads(4)
torch.set_num_interop_threads(2)
MODEL_NAME = r".\"   #path
os.environ["TOKENIZERS_PARALLELISM"] = "false"
THINK_END_TOKEN_ID = 151668  # id du token spécial </think> dans le vocabulaire Qwen3
MAX_NEW_TOKENS = 4096
HISTORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Aura_history.json")
VENDOR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor")
UPLOADS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOADS_DIR, exist_ok=True)
MAX_IMAGES_PER_MESSAGE = 4
REQUIRED_VENDOR_FILES = [
    "katex.min.css",
    "katex.min.js",
    "auto-render.min.js",
    "marked.min.js",
    "purify.min.js",

]


def check_vendor_assets():
    """Vérifie la présence des librairies front-end locales (markdown + LaTeX).
    L'app fonctionne sans elles (repli en texte brut), donc on avertit sans bloquer."""
    missing = [f for f in REQUIRED_VENDOR_FILES if not os.path.exists(os.path.join(VENDOR_DIR, f))]
    fonts_dir = os.path.join(VENDOR_DIR, "fonts")
    fonts_missing = not os.path.isdir(fonts_dir) or not any(
        f.endswith(".woff2") for f in os.listdir(fonts_dir)
    ) if os.path.isdir(VENDOR_DIR) else True
    if missing or fonts_missing:
        print("⚠  Librairies locales manquantes dans ./vendor — markdown/LaTeX en mode dégradé.")
        if missing:
            print("   Fichiers manquants :", ", ".join(missing))
        if fonts_missing:
            print("   Dossier vendor/fonts/ (polices .woff2 de KaTeX) manquant ou vide.")
        print("   Voir les instructions de téléchargement fournies pour le mode 100% hors-ligne.")


print(f"\n✦  Chargement de {MODEL_NAME}… (peut prendre un moment au premier lancement)")

from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)

try:
    from transformers import AutoModelForImageTextToText  # noqa: E402
except ImportError:  # ancienne version de transformers
    AutoModelForImageTextToText = None

IS_VLM = False  # True si le modèle chargé accepte des images 
processor = None  # AutoProcessor (tokenizer + traitement d'images) quand IS_VLM est True
tokenizer = None
model = None


def _try_load_vision_model():
    """Tente de charger MODEL_NAME comme modèle multimodal image-text-to-text
    (ex: Qwen3.5-0.8B). Retourne True seulement si le processor a vraiment un
    composant de traitement d'image ET un chat template exploitable — un
    modèle texte pur peut faire réussir `AutoProcessor.from_pretrained` sans
    remplir ces deux conditions, il ne faut donc pas se fier au seul essai/erreur."""
    global processor, model, IS_VLM
    if AutoModelForImageTextToText is None:
        return False
    try:
        proc = AutoProcessor.from_pretrained(MODEL_NAME)
    except Exception as exc:  # noqa: BLE001
        print(f"ℹ  Pas de processor multimodal ({exc}) — repli sur un modèle texte pur.")
        return False

    has_image_component = getattr(proc, "image_processor", None) is not None
    if not has_image_component:
        print("ℹ  Le processor chargé n'a pas de composant image — repli sur un modèle texte pur.")
        return False

    chat_template = getattr(proc, "chat_template", None) or getattr(
        getattr(proc, "tokenizer", None), "chat_template", None
    )
    if not chat_template:
        print("ℹ  Aucun chat template multimodal trouvé — repli sur un modèle texte pur.")
        return False
    proc.chat_template = chat_template  # s'assure que processor.apply_chat_template le trouve

    try:
        m = AutoModelForImageTextToText.from_pretrained(MODEL_NAME)
    except Exception as exc:  # noqa: BLE001
        print(f"ℹ  Échec du chargement du modèle multimodal ({exc}) — repli sur un modèle texte pur.")
        return False

    processor, model = proc, m
    IS_VLM = True
    return True


if _try_load_vision_model():
    tokenizer = processor.tokenizer
else:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)


if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"✦  Modèle chargé. (mode image+texte : {'oui' if IS_VLM else 'non'})\n")

app = Flask(__name__)

# ──────────────────────────────────────────────────────────────
#  Stockage des conversations (persistant, fichier JSON)
# ──────────────────────────────────────────────────────────────
store_lock = threading.Lock()


def load_store():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if "conversations" in data:
                    return data
        except Exception:
            pass
    return {"conversations": {}}


def save_store():
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(store, f, ensure_ascii=False, indent=2)


store = load_store()


def make_title(message: str) -> str:
    message = " ".join(message.strip().split())
    if not message:
        return "Nouvelle conversation"
    return (message[:42] + "…") if len(message) > 42 else message


def new_conversation() -> str:
    conv_id = uuid.uuid4().hex[:12]
    with store_lock:
        store["conversations"][conv_id] = {
            "id": conv_id,
            "title": "Nouvelle conversation",
            "created": datetime.now().isoformat(timespec="seconds"),
            "messages": [],
        }
        save_store()
    return conv_id


def get_conversation(conv_id):
    return store["conversations"].get(conv_id)


# ──────────────────────────────────────────────────────────────
#  Images entrantes (data-URL base64 → fichier local)
# ──────────────────────────────────────────────────────────────
def save_incoming_images(data_urls):
    """Décode une liste de data-URL base64 (envoyées par le front) et les
    enregistre dans ./uploads. Retourne la liste des noms de fichiers créés.
    Les entrées invalides sont simplement ignorées (l'app ne doit jamais
    planter à cause d'une image corrompue)."""
    saved = []
    for data_url in (data_urls or [])[:MAX_IMAGES_PER_MESSAGE]:
        try:
            b64data = data_url.split(",", 1)[1] if "," in data_url else data_url
            raw = base64.b64decode(b64data)
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            img.thumbnail((1280, 1280))  # évite d'envoyer des images énormes au modèle
            fname = f"{uuid.uuid4().hex[:10]}.jpg"
            img.save(os.path.join(UPLOADS_DIR, fname), "JPEG", quality=88)
            saved.append(fname)
        except Exception as exc:  # noqa: BLE001
            print("⚠  Image ignorée (décodage impossible) :", exc)
    return saved


# ──────────────────────────────────────────────────────────────
#  Streaming + séparation réflexion / contenu
# ──────────────────────────────────────────────────────────────
class ThinkStreamer:
    """
    Streamer compatible avec `model.generate(streamer=...)` qui sépare,
    token par token, le contenu de réflexion (avant </think>) du contenu
    final de la réponse, sans jamais décoder le </think> lui-même.
    """

    def __init__(self, tok, think_end_id=THINK_END_TOKEN_ID):
        self.tokenizer = tok
        self.think_end_id = think_end_id
        self.queue = queue.Queue()
        self.in_thinking = True
        self._stop = object()
        # Tokens pas encore décodés / émis en toute sécurité. Un emoji ou un caractère
        # accentué peut être réparti sur plusieurs tokens ; les décoder un par un casse
        # la séquence UTF-8 et affiche des caractères manquants ou invalides ( ).
        self._pending_ids = []

    def _flush(self, force=False):
        if not self._pending_ids:
            return
        text = self.tokenizer.decode(self._pending_ids, skip_special_tokens=True)
        if not text:
            return
        # Tant que le texte décodé se termine par le caractère de remplacement Unicode,
        # la séquence est incomplète (ex: emoji coupé en plein milieu) : on attend le
        # ou les tokens suivants avant d'émettre quoi que ce soit.
        if not force and text.endswith("\ufffd"):
            return
        self.queue.put(("think" if self.in_thinking else "content", text))
        self._pending_ids = []

    def put(self, value):
        if hasattr(value, "tolist"):
            value = value.tolist()
        if len(value) and isinstance(value[0], list):
            value = value[0]
        for tok_id in value:
            if tok_id == self.think_end_id:
                # On force l'émission de ce qui reste avant de changer de segment,
                # pour ne jamais mélanger la fin de la réflexion avec le contenu.
                self._flush(force=True)
                self.in_thinking = False
                continue
            self._pending_ids.append(tok_id)
            self._flush()

    def end(self):
        self._flush(force=True)
        self.queue.put(self._stop)

    def __iter__(self):
        return self

    def __next__(self):
        item = self.queue.get()
        if item is self._stop:
            raise StopIteration
        return item


class StopOnEvent(StoppingCriteria):
    """Permet d'interrompre model.generate() depuis l'extérieur via un threading.Event."""

    def __init__(self, event: threading.Event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return self.event.is_set()


current_stop_event = None  # référence l'Event de la génération en cours (mono-utilisateur)


def _run_generate(gen_kwargs):
    """Exécute model.generate() dans un thread ; en cas d'erreur, la remonte via le streamer."""
    streamer = gen_kwargs["streamer"]
    try:
        model.generate(**gen_kwargs)
        # En cas de succès (ou d'arrêt propre via StopOnEvent), generate() appelle déjà
        # streamer.end() en interne.
    except Exception as exc:  # noqa: BLE001
        streamer.queue.put(("error", str(exc)))
        streamer.end()


def generate_stream(conv_id: str, user_message: str, think: bool, image_files=None):
    global current_stop_event
    image_files = image_files or []

    conv = get_conversation(conv_id)
    conv["messages"].append({"role": "user", "content": user_message, "images": image_files})
    if conv["title"] == "Nouvelle conversation":
        conv["title"] = make_title(user_message) if user_message else "Image envoyée"
    with store_lock:
        save_store()

    yield f"data: {json.dumps({'type': 'meta', 'conversation_id': conv_id})}\n\n"

    # Le modèle ne reçoit QUE le message envoyé, pas l'historique de la conversation :
    # chaque échange est traité indépendamment (contexte volontairement minimal).
    if IS_VLM and image_files:
        # Chemin multimodal (image-text-to-text) : on ouvre les images
        # sauvegardées et on construit un message "content" mixte image+texte.
        try:
            pil_images = [Image.open(os.path.join(UPLOADS_DIR, f)).convert("RGB") for f in image_files]
            content = [{"type": "image"} for _ in pil_images]
            if user_message:
                content.append({"type": "text", "text": user_message})
            prompt_messages = [{"role": "user", "content": content}]
            prompt_text = processor.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=think,
            )
            model_inputs = processor(text=[prompt_text], images=pil_images, return_tensors="pt").to(model.device)
        except Exception as exc:  # noqa: BLE001
            yield f"data: {json.dumps({'type': 'error', 'message': f'Traitement multimodal impossible : {exc}'})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'stopped': False})}\n\n"
            return
    else:
        prompt_messages = [{"system":"you're Aura created by Sanogo. you're helpful assistant", "role": "user", "content": user_message}]
        prompt_text = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=think,
        )
        model_inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)

    streamer = ThinkStreamer(tokenizer)
    stop_event = threading.Event()
    current_stop_event = stop_event

    sampling = (
        dict(temperature=0.8, top_p=0.9, top_k=40)
        if think
        else dict(temperature=0.9, top_p=0.85, top_k=100)
    )

    gen_kwargs = dict(
        **model_inputs,
        streamer=streamer,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        stopping_criteria=StoppingCriteriaList([StopOnEvent(stop_event)]),
        **sampling,
    )
    with torch.inference_mode():
        thread = threading.Thread(target=_run_generate, args=(gen_kwargs,), daemon=True)
        thread.start()

    full_content = ""
    had_error = False
    for kind, piece in streamer:
        if kind == "error":
            had_error = True
            yield f"data: {json.dumps({'type': 'error', 'message': piece})}\n\n"
            break
        if kind == "content":
            full_content += piece
        yield f"data: {json.dumps({'type': kind, 'token': piece})}\n\n"

    thread.join()
    stopped = stop_event.is_set()
    current_stop_event = None

    if not had_error and full_content:
        conv["messages"].append({"role": "assistant", "content": full_content})
        with store_lock:
            save_store()

    yield f"data: {json.dumps({'type': 'done', 'stopped': stopped})}\n\n"


# ──────────────────────────────────────────────────────────────
#  Routes Flask
# ──────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return HTML


@app.route("/stream", methods=["POST"])
def stream():
    data = request.json or {}
    message = (data.get("message") or "").strip()
    think = bool(data.get("think", False))
    conv_id = data.get("conversation_id")
    images_b64 = data.get("images") or []

    if not message and not images_b64:
        return {"error": "message vide"}, 400
    if images_b64 and not IS_VLM:
        return {
            "error": "Le modèle actuellement chargé ne comprend pas les images. "
                             }, 400
    if not conv_id or not get_conversation(conv_id):
        conv_id = new_conversation()

    image_files = save_incoming_images(images_b64)

    return Response(
        stream_with_context(generate_stream(conv_id, message, think, image_files)),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/vendor/<path:filename>")
def vendor_files(filename):
    return send_from_directory(VENDOR_DIR, filename)


@app.route("/uploads/<path:filename>")
def uploaded_files(filename):
    return send_from_directory(UPLOADS_DIR, filename)


@app.route("/stop", methods=["POST"])
def stop():
    if current_stop_event is not None:
        current_stop_event.set()
    return {"status": "ok"}


@app.route("/capabilities", methods=["GET"])
def capabilities():
    return {"vision": IS_VLM}


@app.route("/conversations", methods=["GET"])
def list_conversations():
    convs = sorted(store["conversations"].values(), key=lambda c: c["created"], reverse=True)
    return {"conversations": [{"id": c["id"], "title": c["title"], "created": c["created"]} for c in convs]}


@app.route("/conversations/new", methods=["POST"])
def create_conversation():
    return {"id": new_conversation()}


@app.route("/conversations/<conv_id>", methods=["GET"])
def get_conversation_route(conv_id):
    conv = get_conversation(conv_id)
    if not conv:
        return {"error": "introuvable"}, 404
    return conv


@app.route("/conversations/<conv_id>", methods=["DELETE"])
def delete_conversation(conv_id):
    with store_lock:
        store["conversations"].pop(conv_id, None)
        save_store()
    return {"status": "ok"}


# ──────────────────────────────────────────────────────────────
with open("Orion.html", "r", encoding="utf-8" )as f:
    HTML =rf'"""{f.read()}"""'
# ──────────────────────────────────────────────────────────────
#  Lancement
# ──────────────────────────────────────────────────────────────
def open_browser():
    time.sleep(1)
    webbrowser.open("http://localhost:5000")


if __name__ == "__main__":
    check_vendor_assets()
    print("\n✦  Aura App — http://localhost:5000\n")
    threading.Thread(target=open_browser, daemon=True).start()
    app.run(debug=False, threaded=True, port=5000)
