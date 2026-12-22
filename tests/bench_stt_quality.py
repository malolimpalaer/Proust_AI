# -*- coding: utf-8 -*-
"""Compare la qualité de transcription de plusieurs tailles de Whisper."""
import os
import time
from pathlib import Path

import torch

_dll = Path(torch.__file__).parent / "lib"
if os.name == "nt" and _dll.is_dir():
    os.add_dll_directory(str(_dll))

from faster_whisper import WhisperModel

WAVS = [r"C:\AI\Proust_AI\tmp\conv_0.wav", r"C:\AI\Proust_AI\tmp\conv_1.wav"]
PROMPT = (
    "Conversation intime avec Marcel Proust, où il est question de Combray, "
    "de la madeleine, des Guermantes, d'Albertine, de Swann et du temps perdu."
)
HOT = "Proust, Combray, Illiers, madeleine, Guermantes, Swann, Odette, Albertine"


def run(name, device, compute):
    print(f"\n=== {name} / {device} / {compute} ===", flush=True)
    m = WhisperModel(name, device=device, compute_type=compute)
    for wav in WAVS:
        t0 = time.time()
        segments, _ = m.transcribe(
            wav,
            language="fr",
            beam_size=5,
            best_of=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300, "speech_pad_ms": 200},
            condition_on_previous_text=False,
            initial_prompt=PROMPT,
            hotwords=HOT,
            temperature=0.0,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        print(f"  {time.time() - t0:.2f}s : {text}", flush=True)


for args in (
    ("small", "cuda", "int8_float16"),
    ("medium", "cuda", "int8_float16"),
):
    try:
        run(*args)
    except Exception as exc:
        print("échec:", exc, flush=True)
