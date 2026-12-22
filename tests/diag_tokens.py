# -*- coding: utf-8 -*-
"""Diagnostic : vérifie que les morceaux du flux ne collent pas les mots."""
import json
import sys
import urllib.request

sys.path.insert(0, r"C:\AI\Proust_AI\app")
from proust_engine import SentenceAccumulator, clean_chunk

BASE = "http://127.0.0.1:8000"


def stream(text):
    payload = json.dumps({"text": text, "style": "voice"}, ensure_ascii=False).encode()
    req = urllib.request.Request(
        BASE + "/api/chat", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    tokens, sentences = [], []
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:].strip())
            if ev["type"] == "token":
                tokens.append(ev["text"])
            elif ev["type"] == "sentence":
                sentences.append(ev["text"])
    return tokens, sentences


tokens, sentences = stream("Parlez-moi de votre chambre de Combray.")
print("nb tokens:", len(tokens))
print("premiers tokens:", [repr(t) for t in tokens[:15]])
glued = [
    (repr(a), repr(b)) for a, b in zip(tokens, tokens[1:])
    if a and b and a[-1].isalnum() and b[0].isalnum()
]
print("collages détectés dans le flux:", len(glued), glued[:8])

acc = SentenceAccumulator()
out = []
for t in tokens:
    out.extend(acc.feed(clean_chunk(t)))
out.extend(acc.flush())
print("phrases reconstruites:")
for s in out:
    print("  -", s)
