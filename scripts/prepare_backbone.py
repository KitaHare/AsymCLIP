"""Convert Official OpenAI CLIP `ViT-L-14-336px.pt` TorchScript into 518px `backbone.npz`.

Official OpenAI checkpoint download URL:
  https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from asymclip.backbone import load_clip_backbone_arrays


def main() -> None:
    p = argparse.ArgumentParser(description="Convert OpenAI ViT-L-14-336px.pt to 518px backbone.npz")
    p.add_argument("--clip", type=Path, required=True, help="Path to official ViT-L-14-336px.pt")
    p.add_argument("--output", type=Path, required=True, help="Output .npz path (e.g. weights/backbone_518.npz)")
    p.add_argument("--side", type=int, default=518, help="Target input resolution (default: 518 -> 37x37 grid)")
    args = p.parse_args()

    arrays = load_clip_backbone_arrays(args.clip, side=args.side)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".writing.npz")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.replace(args.output)
    print(f"[OK] Saved {args.output} ({len(arrays)} arrays, {args.output.stat().st_size / (1024 ** 2):.1f} MB)")


if __name__ == "__main__":
    main()
