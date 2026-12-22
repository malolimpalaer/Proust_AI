# -*- coding: utf-8 -*-
"""Test unitaire du découpeur de phrases (sans modèle)."""
import sys

sys.path.insert(0, r"C:\AI\Proust_AI\app")
from proust_engine import SentenceAccumulator, clean_chunk

tokens = [
    "Elle ", "était ", "un ", "sanctuaire ", "où ", "le ", "temps ", "semblait ",
    "se ", "suspendre ", "sous ", "l’effet ", "d’une ", "lumière ", "diffuse ",
    "et ", "changeante ", "qui ", "altérait ", "les ", "formes ", "des ", "objets ",
    "avec ", "une ", "douceur ", "mélancolique. ",
]

acc = SentenceAccumulator()
for i, t in enumerate(tokens):
    pieces = acc.feed(clean_chunk(t))
    if pieces:
        print(f"après token {i} ({t!r}) -> {[repr(p) for p in pieces]}")
print("reste buffer:", repr(acc.buf))
print("flush:", [repr(p) for p in acc.flush()])
