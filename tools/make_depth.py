"""Génère une carte de profondeur du portrait (une seule fois).

Utilise Depth Anything V2 (small) sur CPU pour ne pas toucher à la VRAM du
cerveau ni de la voix. Sortie : assets/proust_depth.png, alignée sur le
portrait 1550x1937.
"""

from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(r"C:\AI\Proust_AI")
SRC = ROOT / "assets" / "proust_portrait.jpg"
DST = ROOT / "assets" / "proust_depth.png"


def main() -> None:
    from transformers import pipeline

    img = Image.open(SRC).convert("RGB")
    print(f"portrait {img.size}")
    depth = pipeline(
        "depth-estimation",
        model="depth-anything/Depth-Anything-V2-Small-hf",
        device=-1,
    )
    out = depth(img)
    d = np.asarray(out["predicted_depth"], dtype=np.float32)
    d = np.squeeze(d)
    print("profondeur brute", d.shape, float(d.min()), float(d.max()))

    # Le modèle sort une résolution multiple de 14 : on ramène à la taille du
    # portrait avec un lissage bilinéaire, puis on normalise en niveaux de gris.
    d = (d - d.min()) / max(1e-6, d.max() - d.min())
    pil = Image.fromarray((d * 255).astype(np.uint8), mode="L")
    pil = pil.resize(img.size, Image.BILINEAR)
    DST.parent.mkdir(parents=True, exist_ok=True)
    pil.save(DST, optimize=True)
    print(f"écrit {DST} ({DST.stat().st_size / 1024:.0f} Ko)")


if __name__ == "__main__":
    main()
