# -*- coding: utf-8 -*-
"""Test de bout en bout : réponse vocale + mémoire persistante."""
import json
import time
import urllib.request

BASE = "http://127.0.0.1:8000"


def ask(text, sid=""):
    payload = json.dumps(
        {"text": text, "session_id": sid, "style": "voice"},
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        BASE + "/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    audio = 0
    done = {}
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:].strip())
            if ev["type"] == "audio":
                audio += 1
            elif ev["type"] == "done":
                done = ev
    print(
        f"  {time.time() - t0:5.1f}s | 1er token {done.get('first_token_seconds')}s"
        f" | 1er audio {done.get('first_audio_seconds')}s | {audio} audios"
    )
    print("  >", done.get("text"))
    print("  faits:", done.get("facts"))
    return done.get("session_id", sid)


if __name__ == "__main__":
    print("--- tour 1 ---")
    sid = ask("Bonjour, je m'appelle Malo, j'ai 32 ans et j'habite a Lyon.")
    print("--- tour 2 : memoire ---")
    ask("Quel est mon prenom, et quel age ai-je ?", sid)
    print("session :", sid)
