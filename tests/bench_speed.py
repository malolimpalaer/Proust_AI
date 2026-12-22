# -*- coding: utf-8 -*-
"""Compare la vitesse de décodage avec et sans torch.compile."""
import os
import sys
import time

sys.path.insert(0, r"C:\AI\Proust_AI\app")
from proust_engine import ProustEngine

import torch

eng = ProustEngine()
t0 = time.time()
eng.load()
print(f"chargement {time.time() - t0:.1f}s", flush=True)


def measure(label, n_tokens=40):
    msgs = [{"role": "user", "content": "Racontez-moi une soirée à Combray."}]
    t0 = time.time()
    first = None
    n = 0
    for _ in eng.stream(msgs, style="voice", max_new_tokens=n_tokens):
        if first is None:
            first = time.time() - t0
        n += 1
    dt = time.time() - t0
    print(f"{label:22s} premier {first:5.2f}s | {n:3d} tok en {dt:5.2f}s | {n / dt:5.1f} tok/s", flush=True)


measure("compile (chaud)")
measure("compile (2e prompt)")

torch._dynamo.config.disable = True
print("torch.compile désactivé", flush=True)
measure("eager (1er)")
measure("eager (2e)")
