# -*- coding: utf-8 -*-
"""Compare Whisper small/medium sur le même extrait, CPU vs GPU."""
import os
import time
from pathlib import Path

import torch

# CTranslate2 a besoin des DLL CUDA 12 livrées avec torch sur Windows.
_dll = Path(torch.__file__).parent / "lib"
if os.name == "nt" and _dll.is_dir():
    os.add_dll_directory(str(_dll))

from faster_whisper import WhisperModel

WAV = r"C:\AI\Proust_AI\tmp\stt_test.wav"
PROMPT = (
    "Conversation intime avec Marcel Proust, où il est question de Combray, "
    "de la madeleine, des Guermantes, d'Albertine, de Swann et du temps perdu."
)
HOT = ["Proust", "Combray", "Illiers", "madeleine", "Guermantes", "Swann",
       "Odette", "Albertine", "Charlus", "Balbec", "Doncières", "Venise"]


def run(name, device, compute):
    print(f"\n=== {name} / {device} / {compute} ===", flush=True)
    t0 = time.time()
    m = WhisperModel(name, device=device, compute_type=compute)
    print(f"chargement {time.time() - t0:.1f}s", flush=True)
    t0 = time.time()
    segments, info = m.transcribe(
        WAV,
        language="fr",
        beam_size=5,
        best_of=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300, "speech_pad_ms": 200},
        condition_on_previous_text=False,
        initial_prompt=PROMPT,
        hotwords=", ".join(HOT),
        temperature=0.0,
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.4,
    )
    text = " ".join(s.text.strip() for s in segments).strip()
    print(f"{time.time() - t0:.2f}s : {text!r}", flush=True)


try:
    run("medium", "cuda", "int8_float16")
except Exception as exc:
    print("medium cuda échec:", exc, flush=True)
    run("medium", "cpu", "int8")
