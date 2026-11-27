"""Single-Image Zero-Shot Anomaly Detection Demo for AsymCLIP (PyTorch, .pt or Ascend .npz).

Example:
  python scripts/demo_infer.py \
    --backbone weights/backbone_518.npz \
    --checkpoint checkpoints/asymclip_visa12_ascend.npz \
    --image path/to/defect.png \
    --class-name "carpet" \
    --save-vis demo_out.png
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from asymclip.backbone import VanillaCLIPText, VanillaCLIPVisionDual, load_clip_backbone_arrays
from asymclip.data import SIDE, preprocess_np, tokenize_class_prompt
from asymclip.model import load_checkpoint
from asymclip.selfref import make_excl_mask


def save_visualization(orig_rgb: np.ndarray, heatmap: np.ndarray, det_score: float, cls_name: str, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lo, hi = float(heatmap.min()), float(heatmap.max())
    hm_vis = (heatmap - lo) / (hi - lo + 1e-8)

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2), dpi=160)
    axes[0].imshow(orig_rgb)
    axes[0].set_title(f"Input ({cls_name})", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    im1 = axes[1].imshow(hm_vis, cmap="jet", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Anomaly Heatmap (raw max={hi:.2f})", fontsize=11, fontweight="bold")
    axes[1].axis("off")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(orig_rgb)
    axes[2].imshow(hm_vis, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
    axes[2].set_title(f"Overlay | CLS det={det_score:.4f}", fontsize=11, fontweight="bold")
    axes[2].axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Run AsymCLIP single-image zero-shot anomaly detection")
    p.add_argument("--backbone", type=Path, required=True, help="Path to backbone_518.npz or ViT-L-14-336px.pt")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to asymclip_visa12_*.npz or *.pt")
    p.add_argument("--image", type=Path, required=True, help="Input RGB image path")
    p.add_argument("--class-name", type=str, required=True, help="Natural English object/texture name (e.g. 'carpet', 'metal nut')")
    p.add_argument("--dual-b", action="store_true", help="Enable optional zero-parameter bidirectional self-reference (dual_b)")
    p.add_argument("--sigma", type=float, default=0.7)
    p.add_argument("--save-vis", type=Path, default=None, help="Optional output PNG path for 3-panel visualization")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    backbone = load_clip_backbone_arrays(args.backbone)
    text_net = VanillaCLIPText(backbone, device)
    norm_ids, anom_ids = tokenize_class_prompt(args.class_name)
    anc = text_net.encode_class_anchor(norm_ids, anom_ids)[None, :, :]  # [1, 768, 2]
    del text_net

    vis_net = VanillaCLIPVisionDual(backbone, device, vv_start_layer=6)
    model = load_checkpoint(args.checkpoint, device=device)
    excl_r1 = make_excl_mask(37, radius=1, device=device)

    with Image.open(args.image) as im:
        rgb_518 = np.asarray(im.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BICUBIC))
        img_t = torch.as_tensor(preprocess_np(im)[None], dtype=torch.float32, device=device)

    qkv4, vv24, cls_768 = vis_net(img_t)
    out = model.predict_maps_and_det(qkv4, vv24, cls_768, anc, excl_r1=excl_r1, sigma=args.sigma, compute_dual_b=args.dual_b)
    hmap = (out["db_map"] if args.dual_b else out["raw_map"])[0].cpu().numpy()
    det_score = float(out["det_score"][0].item())

    mode_str = "db_s07 (+dual_b)" if args.dual_b else "raw_s07"
    print(
        f"[AsymCLIP Demo | {mode_str}] class='{args.class_name}' | "
        f"det_score={det_score:.4f} | map_min={hmap.min():.3f} | map_max={hmap.max():.3f} | map_p99={np.percentile(hmap, 99):.3f}"
    )
    if args.save_vis is not None:
        save_visualization(rgb_518, hmap, det_score, args.class_name, args.save_vis)
        print(f"[OK] Saved heatmap visualization to {args.save_vis}")


if __name__ == "__main__":
    main()
