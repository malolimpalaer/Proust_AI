# -*- coding: utf-8 -*-
"""Test bout en bout de l'API vocale (texte -> SSE -> audio XTTS)."""
import json
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8000"


def post_chat(text, session_id=""):
    payload = json.dumps(
        {"text": text, "session_id": session_id, "style": "voice"},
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
    answer = ""
    sid = session_id
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:].strip())
            t = time.time() - t0
            if ev["type"] == "token":
                sys.stdout.write(ev["text"])
                sys.stdout.flush()
            elif ev["type"] == "audio":
                audio += 1
                print(f"\n  [audio #{audio} à {t:.1f}s : {ev['text'][:60]!r}]")
            elif ev["type"] == "done":
                answer = ev["text"]
                sid = ev.get("session_id", sid)
                print(
                    f"\n  [fin {t:.1f}s | 1er audio {ev.get('first_audio_seconds')}s"
                    f" | {ev.get('sentences')} phrases]"
                )
                print(f"  [faits: {ev.get('facts')}]")
            elif ev["type"] == "error":
                print(f"\n  [ERREUR {ev['text']}]")
    return answer, sid, audio


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "Bonjour, comment allez-vous ?"
    answer, sid, audio = post_chat(text)
    print("\n--- session:", sid)
    print("--- réponse:", answer)
    print("--- audios:", audio)
