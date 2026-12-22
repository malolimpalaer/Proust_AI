# -*- coding: utf-8 -*-
"""Mesure la vitesse de génération brute du cerveau Proust."""
import time
import sys
sys.path.insert(0, r"C:\AI\Proust_AI\app")
from proust_engine import ProustEngine

eng = ProustEngine()
t0 = time.time()
eng.load()
print(f"chargement {time.time()-t0:.1f}s")

msgs = eng.build_messages([], "Bonjour, comment allez-vous ?", style="voice")
t0 = time.time()
n = 0
first = None
for chunk in eng.stream(msgs, style="voice"):
    if first is None:
        first = time.time() - t0
    n += 1
    sys.stdout.write(chunk)
    sys.stdout.flush()
dt = time.time() - t0
print(f"\n\n{dt:.2f}s | premier token {first:.2f}s | {n} chunks | {n/dt:.1f} chunks/s")
