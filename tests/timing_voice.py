# -*- coding: utf-8 -*-
"""Mesure la latence perçue d'un tour vocal complet (STT -> LLM -> XTTS).

Usage :
    python tests\\timing_voice.py            # 1 tour
    python tests\\timing_voice.py 3          # 3 tours

Les évènements SSE sont horodatés à la réception : on voit donc le délai
réel entre l'envoi de la question et le premier son.
"""
import json
import sys
import time
import urllib.request
import uuid

URL = "http://127.0.0.1:8000/api/voice"
WAV = r"C:\AI\Proust_AI\tmp\stt_test.wav"


def post_audio(session_id: str, wav: str):
    boundary = "----proust" + uuid.uuid4().hex
    parts = []
    with open(wav, "rb") as f:
        audio = f.read()
    for name, value in (("session_id", session_id), ("style", "voice")):
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode()
        )
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; "
        f"filename=\"utterance.wav\"\r\nContent-Type: audio/wav\r\n\r\n".encode()
    )
    parts.append(audio)
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    body = b"".join(parts)
    req = urllib.request.Request(
        URL,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=300)


def run_turn(session_id: str) -> dict:
    t0 = time.time()
    stats = {"stt": None, "first_token": None, "first_audio": None, "audio": 0, "done": None}
    with post_audio(session_id, WAV) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            try:
                ev = json.loads(line[5:].strip())
            except Exception:
                continue
            dt = time.time() - t0
            kind = ev.get("type")
            if kind == "stt_seconds":
                stats["stt"] = ev.get("seconds")
            elif kind == "token" and stats["first_token"] is None:
                stats["first_token"] = dt
            elif kind == "audio":
                stats["audio"] += 1
                if stats["first_audio"] is None:
                    stats["first_audio"] = dt
            elif kind == "done":
                stats["done"] = dt
                stats["text"] = ev.get("text", "")
                stats["sentences"] = ev.get("sentences")
                stats["stt_server"] = ev.get("stt_seconds")
                stats["first_audio_server"] = ev.get("first_audio_seconds")
    return stats


def main() -> None:
    turns = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    session = "timing-" + uuid.uuid4().hex[:8]
    for i in range(turns):
        s = run_turn(session)
        print(f"--- tour {i + 1} ---", flush=True)
        print(
            f"  STT {s['stt']}s | 1er token {s['first_token']:.2f}s | "
            f"1er son {s['first_audio']:.2f}s | fin {s['done']:.2f}s | {s['audio']} audios",
            flush=True,
        )
        print(f"  > {(s.get('text') or '')[:180]}", flush=True)


if __name__ == "__main__":
    main()
