# server.py — Proust AI V4
# Place this file and index.html together in C:\Proust_AI, then run:
#     python server.py
# The model loads, the page is served, and your browser opens by itself.

from unsloth import FastLanguageModel  # must be imported before transformers

import json
import re
import socket
import sys
import threading
import unicodedata
import webbrowser
from pathlib import Path
from threading import Thread

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel
from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
# None = recherche automatique dans le dossier du script (C:\Proust_AI).
# Sinon, mettez le chemin exact du dossier du modèle, ou passez-le en argument :
#     python server.py "C:\Proust_AI\mon-dossier"
MODEL_PATH = None
HOST = "127.0.0.1"  # adresse utilisée sur le PC lui-même
BIND = "0.0.0.0"    # écoute aussi sur le réseau local (Mac, téléphone...). Mettez "127.0.0.1" pour garder le site privé.


def lan_ip() -> str:
    """Adresse du PC sur le réseau local, à taper sur le Mac."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))  # aucune donnée envoyée, sert juste à trouver la bonne carte réseau
            return s.getsockname()[0]
    except OSError:
        return "adresse-du-pc"


def pick_port(start: int = 8000, tries: int = 20) -> int:
    """Premier port libre à partir de 8000 (évite l'erreur 'Errno 10048')."""
    for p in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex((HOST, p)) != 0:  # rien n'écoute sur ce port
                return p
    raise SystemExit("Aucun port libre entre 8000 et 8019.")


PORT = pick_port()
if PORT != 8000:
    print(f"Le port 8000 est déjà utilisé (un ancien serveur tourne peut-être encore). Utilisation du port {PORT}.")
MAX_HISTORY_TURNS = 6  # recent exchanges kept in the prompt (12 GB card)

# Gemma 2 has no "system" role, so the persona is prepended to the first
# user message of the prompt. It keeps the model in character.
PERSONA = (
    "Tu es Marcel Proust, l'écrivain. Tu t'exprimes toujours à la première "
    "personne, en français, dans ta langue littéraire. Tu ne parles jamais "
    "d'informatique, de données, de code ni d'intelligence artificielle, tu "
    "n'utilises aucun emoji, et tu ne parles jamais de toi à la troisième "
    "personne. Tu prends pour réels les lieux et les personnes que "
    "l'interlocuteur évoque. Tu réponds comme dans une vraie conversation : "
    "tu t'adaptes à l'humeur de l'interlocuteur, et s'il est en colère "
    "tu restes calme, humain et bref."
)
STYLES = {
    "tres_court": {
        "rule": "Réponds en une ou deux phrases très courtes.",
        "max_new_tokens": 90,
        "temperature": 0.7,
    },
    "normal": {
        "rule": "Réponds en trois à cinq phrases.",
        "max_new_tokens": 220,
        "temperature": 0.8,
    },
    "long": {
        "rule": "Réponds en un ou deux paragraphes, avec ampleur.",
        "max_new_tokens": 450,
        "temperature": 0.85,
    },
}

EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50\uFE0F\u200D]")

# --- Détection de la colère : Proust répond alors court et calme ---
ANGRY_RULE = (
    "L'interlocuteur est en colère ou t'adresse des reproches. Réponds avec calme, "
    "dignité et délicatesse, en une à trois phrases courtes au maximum : reconnais "
    "simplement sa contrariété, sans te justifier longuement, sans paragraphe, "
    "sans leçon et sans te moquer."
)
ANGRY = re.compile(
    r"\b(nul|nulle|nuls|con|conne|cons|idiot\w*|stupide\w*|debile\w*|imbecile\w*|"
    r"merde|putain|bordel|nique\w*|ferme[- ]?la|tais[- ]?toi|ta gueule|ordure|pourri\w*|"
    r"inutile\w*|enerv\w*|saoul\w*|soul\w*|agac\w*|marre|furieu\w*|colere|fache\w*|"
    r"deteste\w*|horrible|ridicule|insupportable|exasper\w*|arrete|"
    r"comprends? rien|sers? a rien|sert a rien|en ai assez|ras le bol)\b"
)


def is_angry(text: str) -> bool:
    plain = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    letters = [c for c in text if c.isalpha()]
    shouting = len(letters) > 6 and sum(c.isupper() for c in letters) / len(letters) > 0.6
    return bool(ANGRY.search(plain)) or shouting or "!!" in text


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def find_model_dir(root: str) -> str:
    """Return the folder holding the model: the root itself, or its newest
    checkpoint-* subfolder (training saves adapters there)."""
    base = Path(root)
    candidates = [base] + sorted(
        (p for p in base.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        reverse=True,
    )
    for c in candidates:
        if (c / "adapter_config.json").exists() or (c / "config.json").exists():
            return str(c)
    found = [p.name for p in base.iterdir()] if base.exists() else "(dossier introuvable)"
    raise SystemExit(
        f"\nAucun modèle trouvé dans {root}.\nContenu : {found}\n"
        "Cherchez le dossier qui contient adapter_config.json (ou config.json) "
        "et mettez son chemin dans MODEL_PATH.\n"
    )


def auto_find_model() -> str:
    """Cherche tous les dossiers de modèle sous le projet (hors venv)
    et prend le plus récemment modifié."""
    root = Path(__file__).resolve().parent.parent
    found = {}
    for name in ("adapter_config.json", "config.json"):
        for f in root.rglob(name):
            if any(part in ("venv", ".venv", "site-packages", "__pycache__") for part in f.parts):
                continue
            found[f.parent] = f.stat().st_mtime
    if not found:
        raise SystemExit(
            f"\nAucun modèle trouvé sous {root}.\n"
            "Dans PowerShell, tapez :\n"
            '  Get-ChildItem C:\\ -Recurse -Filter adapter_config.json -ErrorAction SilentlyContinue | Select FullName\n'
            "puis relancez avec le dossier trouvé :\n"
            '  python server.py "C:\\chemin\\du\\dossier"\n'
        )
    ranked = sorted(found.items(), key=lambda kv: kv[1], reverse=True)
    print("Modèles trouvés (le plus récent d'abord) :")
    for p, _ in ranked:
        print("  -", p)
    return str(ranked[0][0])


if len(sys.argv) > 1:
    MODEL_DIR = find_model_dir(sys.argv[1])
elif MODEL_PATH:
    MODEL_DIR = find_model_dir(MODEL_PATH)
else:
    MODEL_DIR = auto_find_model()
print(f"Chargement du modèle depuis : {MODEL_DIR}")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_DIR,
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)

# Stop at Gemma's turn markers, so the model never invents the next turn.
STOP_IDS = [
    i
    for i in {
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<end_of_turn>"),
        tokenizer.convert_tokens_to_ids("<start_of_turn>"),
    }
    if i is not None and i >= 0
]

# ----------------------------------------------------------------------------
# API
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent   # racine du projet
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Modes d'écriture et bouton « Arrêter » ---
Q_RULE = (
    "L'interlocuteur vient de répondre à une question du Questionnaire de Proust. "
    "Commente sa réponse avec finesse et une pointe d'humour, en une ou deux phrases "
    "courtes, sans poser de question."
)
LETTRE_RULE = (
    "Réponds sous la forme d'une lettre : une salutation (par exemple « Cher ami, »), "
    "un corps de lettre de deux ou trois paragraphes, une formule d'adieu, puis la "
    "signature « M. P. »."
)
STOPS: dict[str, threading.Event] = {}


class StopOnEvent(StoppingCriteria):
    """Interrompt la génération dès que la page demande l'arrêt."""

    def __init__(self, event: threading.Event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return torch.full(
            (input_ids.shape[0],), self.event.is_set(),
            dtype=torch.bool, device=input_ids.device,
        )


class Message(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]
    style: str = "normal"
    mode: str = "libre"  # libre | lettre | questionnaire
    id: str = ""


@app.get("/")
def index():
    page = BASE_DIR / "web" / "index.html"
    if not page.exists():
        return HTMLResponse(
            f"<meta charset='utf-8'><body style='font:20px Georgia;padding:3rem'>"
            f"<h2>index.html introuvable</h2>"
            f"<p>Copiez <b>index.html</b> dans <code>{BASE_DIR}</code> "
            f"(à côté de server.py), puis rechargez cette page.</p></body>",
            status_code=404,
        )
    return FileResponse(page)


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/stop")
def stop(body: dict):
    ev = STOPS.get(body.get("id", ""))
    if ev:
        ev.set()
    return {"ok": True}


@app.post("/chat")
def chat(req: ChatRequest):
    style = STYLES.get(req.style, STYLES["normal"])
    angry = False
    if req.mode == "questionnaire":
        style = {"rule": Q_RULE, "max_new_tokens": 110, "temperature": 0.8}
    elif req.mode == "lettre":
        style = {"rule": LETTRE_RULE, "max_new_tokens": 420, "temperature": 0.85}
    else:
        angry = is_angry(req.messages[-1].content)
    last_rule = ANGRY_RULE if angry else style["rule"]
    if angry:
        style = {**style, "max_new_tokens": min(style["max_new_tokens"], 90), "temperature": 0.7}

    history = req.messages[-(MAX_HISTORY_TURNS * 2):]
    msgs = []
    for k, m in enumerate(history):
        role = "model" if m.role == "assistant" else "user"
        content = m.content
        if k == 0 and role == "user":
            r = last_rule if k == len(history) - 1 else style["rule"]
            content = f"{PERSONA} {r}\n\n{content}"
        elif k == len(history) - 1 and role == "user" and k != 0:
            content = f"{content}\n\n({last_rule})"
        msgs.append({"role": role, "content": content})

    # The window may start on a model turn; Gemma wants a user turn first.
    if msgs and msgs[0]["role"] == "model":
        msgs.pop(0)
        if msgs:
            msgs[0]["content"] = f"{PERSONA} {style['rule']}\n\n{msgs[0]['content']}"

    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")

    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )
    stop_event = threading.Event()
    if req.id:
        STOPS[req.id] = stop_event
    gen_kwargs = dict(
        stopping_criteria=StoppingCriteriaList([StopOnEvent(stop_event)]),
        **inputs,
        streamer=streamer,
        max_new_tokens=style["max_new_tokens"],
        do_sample=True,
        temperature=style["temperature"],
        top_p=0.92,
        repetition_penalty=1.08,
        eos_token_id=STOP_IDS,
    )
    Thread(target=model.generate, kwargs=gen_kwargs, daemon=True).start()

    def event_stream():
        try:
            for chunk in streamer:
                chunk = EMOJI.sub("", chunk)
                if chunk:
                    yield f"data: {json.dumps({'t': chunk})}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            stop_event.set()  # page fermée ou arrêt demandé : on libère la carte graphique
            STOPS.pop(req.id, None)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


if __name__ == "__main__":
    url = f"http://{HOST}:{PORT}"
    print(f"\n=== PROUST AI V4 === prêt sur {url}")
    if BIND != "127.0.0.1":
        print(f"Depuis un autre appareil du même réseau : http://{lan_ip()}:{PORT}\n")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=BIND, port=PORT, log_level="warning")