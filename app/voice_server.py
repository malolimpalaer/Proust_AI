# -*- coding: utf-8 -*-
"""
Proust Voice Server — le chef d'orchestre.

Pipeline :
    micro (navigateur, WAV 16 kHz)
        -> /api/voice  (SpeechRecognition / Google, français)
        -> ProustEngine (Gemma 2 9B + LoRA v4, flux de tokens)
        -> phrases -> Proust_Voice (XTTS-v2, port 5002)
        -> SSE : transcription + tokens + audio WAV base64
        -> navigateur : sous-titres, lecture audio, bouche animée

Lancement :
    C:\\AI\\Proust_AI\\.venv\\Scripts\\python.exe voice_server.py
"""

from __future__ import annotations

# Unsloth doit être importé avant transformers : proust_engine s'en charge.
from proust_engine import (
    ProustEngine,
    SentenceAccumulator,
    clean_chunk,
    clean_text,
)

import base64
import json
import os
import re
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import webbrowser
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator, Optional

import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from memory import SessionStore, memory_block, memory_hint

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent          # ...\Proust_AI\app
PROJECT_ROOT = BASE_DIR.parent                      # ...\Proust_AI
TMP_DIR = PROJECT_ROOT / "tmp"
TMP_DIR.mkdir(exist_ok=True)

TTS_URL = os.environ.get("TTS_URL", "http://127.0.0.1:5002").rstrip("/")
HOST = os.environ.get("PROUST_HOST", "127.0.0.1")
PORT = int(os.environ.get("PROUST_PORT", "8000"))
OPEN_BROWSER = os.environ.get("PROUST_OPEN_BROWSER", "1") not in ("0", "false", "no")
TTS_TIMEOUT = float(os.environ.get("TTS_TIMEOUT", "60"))
STT_LANGUAGE = os.environ.get("STT_LANGUAGE", "fr-FR")

store = SessionStore()
engine = ProustEngine()
engine_ready = threading.Event()
engine_error: Optional[str] = None
cancels: dict[str, threading.Event] = {}
cancels_lock = threading.Lock()

# Un seul fil de synthèse : XTTS n'aime pas être appelé en parallèle sur un GPU.
tts_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="xtts")


def pick_port(start: int = 8000, tries: int = 20) -> int:
    for p in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex((HOST, p)) != 0:
                return p
    raise SystemExit("Aucun port libre entre 8000 et 8019.")


# ---------------------------------------------------------------------------
# Chargement du cerveau (en arrière-plan pour servir la page tout de suite)
# ---------------------------------------------------------------------------
def load_engine() -> None:
    global engine_error
    try:
        engine.load()
        engine.warmup()
        engine_ready.set()
    except Exception as exc:
        engine_error = str(exc)
        print(f"[Proust] ERREUR DE CHARGEMENT : {exc}", flush=True)


# ---------------------------------------------------------------------------
# Clients TTS / STT
# ---------------------------------------------------------------------------
def tts_health() -> dict[str, Any]:
    try:
        with urllib.request.urlopen(f"{TTS_URL}/health", timeout=2.5) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def synthesize(
    text: str,
    speed: float = 0.95,
    skip: Optional[threading.Event] = None,
) -> Optional[bytes]:
    """Appelle le service XTTS et renvoie un WAV (ou None si indisponible).

    ``skip`` permet d'abandonner les phrases encore en file quand
    l'utilisateur reprend la parole : inutile de faire chauffer le GPU pour
    un son que personne n'entendra.
    """
    if not text.strip():
        return None
    if skip is not None and skip.is_set():
        return None
    payload = json.dumps(
        {"text": text, "language": "fr", "speed": speed},
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{TTS_URL}/tts",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=TTS_TIMEOUT) as r:
            return r.read()
    except Exception as exc:
        print(f"[TTS] échec : {exc}", flush=True)
        return None


WHISPER_PROMPT = os.environ.get(
    "WHISPER_PROMPT",
    "Conversation intime avec Marcel Proust, où il est question de Combray, "
    "de la madeleine, des Guermantes, d'Albertine, de Swann et du temps perdu.",
)
WHISPER_BEAM = int(os.environ.get("WHISPER_BEAM", "5"))
DEBUG_STT = os.environ.get("PROUST_DEBUG_STT", "0") not in ("0", "false", "no")

WHISPER_HOTWORDS = [
    w.strip()
    for w in os.environ.get(
        "WHISPER_HOTWORDS",
        "Proust,Combray,Illiers,madeleine,Guermantes,Swann,Odette,Albertine,"
        "Charlus,Balbec,Doncières,Venise,mémoire involontaire,temps perdu",
    ).split(",")
    if w.strip()
]

# Phrases que Whisper invente sur du silence ou du bruit.
STT_JUNK = (
    "sous-titres réalisés par",
    "sous-titres realises par",
    "amara.org",
    "merci d'avoir regardé",
    "merci davoir regarde",
    "abonnez-vous",
    "sous-titrage",
    "transcription par",
    "www.",
    "http://",
    "https://",
)


def _clean_transcript(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    low = text.lower().strip(" .!?…")
    if not low:
        return ""
    if any(junk in low for junk in STT_JUNK):
        return ""
    words = low.split()
    if len(words) >= 4 and len(set(words)) == 1:
        return ""
    # Un mot isolé de moins de deux lettres est presque toujours du bruit.
    if len(words) == 1 and len(words[0]) <= 1:
        return ""
    return text


def _audio_ok(path: Path, min_seconds: float = 0.22, min_rms: float = 0.0035) -> bool:
    """Rejette les fichiers vides ou purement soufflants avant Whisper."""
    try:
        import wave

        import numpy as np

        with wave.open(str(path), "rb") as w:
            rate = w.getframerate()
            frames = w.getnframes()
            raw = w.readframes(frames)
        if rate <= 0 or frames / rate < min_seconds:
            return False
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size == 0:
            return False
        return float(np.sqrt(np.mean(audio * audio))) >= min_rms
    except Exception:
        return True


def transcribe(path: Path) -> str:
    """Transcription française : Whisper local d'abord, Google en secours."""
    errors: list[str] = []
    if not _audio_ok(path):
        return ""

    try:
        model = _get_whisper()
        t_setup = time.time()
        segments, _info = model.transcribe(
            str(path),
            language="fr",
            beam_size=WHISPER_BEAM,
            best_of=WHISPER_BEAM,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 300,
                "speech_pad_ms": 200,
            },
            condition_on_previous_text=False,
            initial_prompt=WHISPER_PROMPT,
            hotwords=", ".join(WHISPER_HOTWORDS),
            temperature=0.0,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )
        t_decode = time.time()
        segs = list(segments)
        if DEBUG_STT:
            print(
                f"[STT] setup {t_decode - t_setup:.2f}s / décodage "
                f"{time.time() - t_decode:.2f}s / device {getattr(model, 'device', '?')}",
                flush=True,
            )
        text = _clean_transcript(" ".join(s.text.strip() for s in segs))
        if text:
            return text
        errors.append("whisper: vide")
    except Exception as exc:
        errors.append(f"whisper: {exc}")

    try:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        recognizer.energy_threshold = 250
        recognizer.dynamic_energy_threshold = True
        with sr.AudioFile(str(path)) as source:
            audio = recognizer.record(source)
        text = _clean_transcript(recognizer.recognize_google(audio, language=STT_LANGUAGE))
        if text:
            return text
    except Exception as exc:
        errors.append(f"google: {exc}")

    if errors:
        print(f"[STT] aucune transcription ({' | '.join(errors)})", flush=True)
    return ""


_whisper_model = None
_whisper_lock = threading.Lock()


def _get_whisper():
    global _whisper_model
    with _whisper_lock:
        if _whisper_model is None:
            from faster_whisper import WhisperModel  # type: ignore

            name = os.environ.get("WHISPER_MODEL", "small")
            device = os.environ.get("WHISPER_DEVICE", "cuda").lower()
            compute = os.environ.get(
                "WHISPER_COMPUTE", "int8_float16" if device == "cuda" else "int8"
            )
            if device == "cuda" and os.name == "nt":
                # CTranslate2 charge cublas64_12.dll : il se trouve dans torch.
                try:
                    import torch

                    dll_dir = Path(torch.__file__).parent / "lib"
                    if dll_dir.is_dir():
                        os.add_dll_directory(str(dll_dir))
                except Exception:
                    pass
            print(
                f"[STT] chargement de Whisper « {name} » ({device}, {compute})…",
                flush=True,
            )
            t0 = time.time()
            kwargs = {}
            if device == "cpu":
                kwargs["cpu_threads"] = max(4, (os.cpu_count() or 8) - 2)
            _whisper_model = WhisperModel(
                name,
                device=device,
                compute_type=compute,
                **kwargs,
            )
            print(f"[STT] Whisper prêt en {time.time() - t0:.1f}s", flush=True)
        return _whisper_model


# ---------------------------------------------------------------------------
# SSE
# ---------------------------------------------------------------------------
def sse(event: dict[str, Any]) -> str:
    return "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"


def cancel_session(session_id: str) -> None:
    with cancels_lock:
        ev = cancels.get(session_id)
        if ev:
            ev.set()


def register_cancel(session_id: str) -> threading.Event:
    with cancels_lock:
        old = cancels.get(session_id)
        if old:
            old.set()
        ev = threading.Event()
        cancels[session_id] = ev
        return ev


def generate_stream(
    session_id: str,
    user_text: str,
    style: str = "voice",
) -> Iterator[str]:
    """Générateur SSE complet : transcription, tokens, phrases audio, mémoire."""
    session = store.get(session_id)
    cancel_event = register_cancel(session.id)
    stop_event = threading.Event()
    early_stop = threading.Event()
    request_id = uuid.uuid4().hex[:8]

    def halted() -> bool:
        return stop_event.is_set() or cancel_event.is_set()

    yield sse({"type": "session", "id": session.id})
    yield sse({"type": "user", "text": user_text})
    yield sse({"type": "status", "text": "Proust vous écoute…", "state": "thinking"})

    hint = memory_hint(user_text, session.facts)
    mem = memory_block(session)
    messages = engine.build_messages(
        session.recent(4), user_text, memory=mem, style=style, extra_rule=hint
    )

    acc = SentenceAccumulator()
    full_parts: list[str] = []
    sentence_count = 0
    terminal_sentences = 0
    first_audio_at: Optional[float] = None
    first_token_at: Optional[float] = None
    t0 = time.time()
    pending: deque = deque()

    def audio_event(text: str, wav: bytes) -> str:
        return sse({
            "type": "audio",
            "text": text,
            "wav": base64.b64encode(wav).decode("ascii"),
            "mime": "audio/wav",
        })

    def drain(block: bool = False) -> Iterator[str]:
        """Rend les WAV prêts, dans l'ordre, sans bloquer la génération."""
        nonlocal sentence_count, first_audio_at
        while pending and (block or pending[0][1].done()):
            text, fut = pending.popleft()
            try:
                wav = fut.result()
            except Exception as exc:
                print(f"[TTS] {exc}", flush=True)
                wav = None
            if wav and not cancel_event.is_set():
                if first_audio_at is None:
                    first_audio_at = time.time() - t0
                sentence_count += 1
                yield audio_event(text, wav)

    try:
        with engine.gen_lock:
            for raw in engine.stream(messages, style=style, stop_event=stop_event):
                if halted():
                    break
                chunk = clean_chunk(raw)
                if not chunk:
                    continue
                if first_token_at is None:
                    first_token_at = time.time() - t0
                full_parts.append(chunk)
                yield sse({"type": "token", "text": chunk})

                for sentence in acc.feed(chunk):
                    if halted():
                        break
                    sentence = clean_text(sentence)
                    if not sentence:
                        continue
                    yield sse({"type": "sentence", "text": sentence})
                    # La voix se prépare pendant que le texte continue.
                    pending.append(
                        (sentence, tts_pool.submit(synthesize, sentence, 0.95, cancel_event))
                    )
                    if first_audio_at is None:
                        # Premier son : on met la génération en pause le temps
                        # d'une seule synthèse. Le GPU n'est plus partagé avec
                        # le modèle de langage, XTTS va deux fois plus vite et
                        # l'interlocuteur entend la première phrase ~1,5 s plus
                        # tôt. La suite du texte reprend dès le WAV prêt.
                        yield from drain(block=True)
                    else:
                        yield from drain()
                    if sentence.rstrip().endswith((".", "!", "?", "…")):
                        terminal_sentences += 1
                    if style == "voice" and (
                        terminal_sentences >= 2 or len(pending) + sentence_count >= 3
                    ):
                        # Deux phrases (ou trois morceaux) suffisent à la voix :
                        # on arrête là pour ne pas faire attendre l'interlocuteur.
                        # Les phrases déjà confiées au TTS seront tout de même
                        # prononcées (early_stop, pas une annulation).
                        early_stop.set()
                        stop_event.set()
                        break
                if halted():
                    break

            for sentence in acc.flush():
                if halted() or not sentence.strip():
                    continue
                sentence = clean_text(sentence)
                if not sentence:
                    continue
                yield sse({"type": "sentence", "text": sentence})
                pending.append(
                    (sentence, tts_pool.submit(synthesize, sentence, 0.95, cancel_event))
                )
                yield from drain()

            # Toutes les phrases sont parties : on attend les derniers WAV.
            yield from drain(block=True)

        answer = clean_text("".join(full_parts))
        session.add_turn(user_text, answer)
        store.save(session)

        yield sse({
            "type": "done",
            "text": answer,
            "session_id": session.id,
            "facts": session.facts,
            "turns": len(session.messages) // 2,
            "seconds": round(time.time() - t0, 2),
            "first_token_seconds": round(first_token_at, 2) if first_token_at else None,
            "first_audio_seconds": round(first_audio_at, 2) if first_audio_at else None,
            "sentences": sentence_count,
            "request_id": request_id,
        })
    except Exception as exc:
        import traceback
        traceback.print_exc()
        yield sse({"type": "error", "text": f"Erreur : {exc}"})
    finally:
        with cancels_lock:
            if cancels.get(session.id) is cancel_event:
                cancels.pop(session.id, None)
        # Rend au pilote la mémoire CUDA inutilisée : XTTS et Whisper vivent
        # dans d'autres contextes et n'ont que ~1 Go de marge sur cette carte.
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
app = FastAPI(title="Marcel Proust — temps réel", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if (PROJECT_ROOT / "assets").exists():
    app.mount(
        "/assets",
        StaticFiles(directory=str(PROJECT_ROOT / "assets")),
        name="assets",
    )


class ChatRequest(BaseModel):
    text: str
    session_id: str = ""
    style: str = "voice"


class SessionRequest(BaseModel):
    session_id: str = ""


class TTSRequest(BaseModel):
    text: str
    speed: float = 0.95


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=load_engine, daemon=True).start()
    threading.Thread(target=lambda: _get_whisper(), daemon=True).start()
    if OPEN_BROWSER:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://{HOST}:{PORT}")).start()


@app.get("/")
def index():
    page = PROJECT_ROOT / "web" / "voice.html"
    if not page.exists():
        return HTMLResponse("<h1>voice.html introuvable</h1>", status_code=404)
    return FileResponse(page)


@app.get("/classic")
def classic():
    page = PROJECT_ROOT / "web" / "index.html"
    if page.exists():
        return FileResponse(page)
    return HTMLResponse("<h1>index.html introuvable</h1>", status_code=404)


@app.get("/api/health")
def health() -> dict[str, Any]:
    tts = tts_health()
    return {
        "ok": True,
        "model_ready": engine_ready.is_set(),
        "model_error": engine_error,
        "model_dir": str(engine.model_dir),
        "model_load_seconds": round(engine.load_seconds, 1),
        "tts_ok": bool(tts.get("ok")),
        "tts": tts,
        "gpu": {
            "available": torch.cuda.is_available(),
            "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "allocated_mb": round(torch.cuda.memory_allocated() / 1e6, 1)
            if torch.cuda.is_available() else 0,
        },
    }


@app.post("/api/chat")
def chat(req: ChatRequest) -> StreamingResponse:
    if not engine_ready.is_set():
        raise HTTPException(503, engine_error or "Le modèle est encore en chargement.")
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(400, "Texte vide")
    sid = req.session_id or uuid.uuid4().hex[:16]
    return StreamingResponse(
        generate_stream(sid, text, req.style),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.post("/api/voice")
async def voice(
    audio: UploadFile = File(...),
    session_id: str = Form(""),
    style: str = Form("voice"),
) -> StreamingResponse:
    if not engine_ready.is_set():
        raise HTTPException(503, engine_error or "Le modèle est encore en chargement.")

    suffix = Path(audio.filename or "utterance.wav").suffix or ".wav"
    path = TMP_DIR / f"utt_{uuid.uuid4().hex[:10]}{suffix}"
    data = await audio.read()
    path.write_bytes(data)

    t0 = time.time()
    try:
        text = transcribe(path)
    except Exception as exc:
        raise HTTPException(422, f"Je n'ai pas compris : {exc}")
    finally:
        try:
            path.unlink(missing_ok=True)
        except Exception:
            pass
    if not text:
        # Silence, bruit ou hallucination de Whisper : on ne dérange pas
        # l'utilisateur avec une erreur, on se remet simplement à écouter.
        def quiet() -> Iterator[str]:
            yield sse({"type": "no_speech"})

        return StreamingResponse(
            quiet(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    sid = session_id or uuid.uuid4().hex[:16]
    print(f"[STT] {time.time() - t0:.2f}s : {text!r}", flush=True)

    def stream() -> Iterator[str]:
        yield sse({"type": "stt_seconds", "seconds": round(time.time() - t0, 2)})
        yield from generate_stream(sid, text, style)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.post("/api/cancel")
def cancel(req: SessionRequest) -> dict:
    cancel_session(req.session_id)
    return {"ok": True}


@app.post("/api/undo")
def undo(req: SessionRequest) -> dict:
    """Retire le dernier échange : sert au bouton « Régénérer »."""
    if not req.session_id:
        raise HTTPException(400, "session_id manquant")
    session = store.get(req.session_id)
    text = session.pop_turn()
    store.save(session)
    return {"ok": True, "text": text or ""}


@app.post("/api/reset")
def reset(req: SessionRequest) -> dict:
    session = store.reset(req.session_id)
    return {"ok": True, "session": session.to_public()}


@app.get("/api/session/{session_id}")
def get_session(session_id: str) -> dict:
    return store.get(session_id).to_public()


@app.get("/api/sessions")
def list_sessions() -> dict:
    return {"sessions": store.list()}


@app.post("/api/tts")
def tts_proxy(req: TTSRequest) -> Response:
    wav = synthesize(req.text, speed=req.speed)
    if not wav:
        raise HTTPException(503, "Service XTTS indisponible")
    return Response(content=wav, media_type="audio/wav")


@app.get("/api/tts/health")
def tts_status() -> dict:
    return tts_health()


if __name__ == "__main__":
    PORT = pick_port(PORT)
    url = f"http://{HOST}:{PORT}"
    print("=" * 62)
    print("  MARCEL PROUST — CONVERSATION VOCALE TEMPS RÉEL")
    print(f"  Interface : {url}")
    print(f"  Voix XTTS : {TTS_URL}")
    print("=" * 62, flush=True)
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
