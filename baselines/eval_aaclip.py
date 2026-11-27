"""Standalone PyTorch Evaluator for AA-CLIP (CVPR 2025) under the Unified 518x518 Protocol.

Consumes official OpenAI CLIP (`ViT-L-14-336px.pt` or 518px `backbone.npz`) + AA-CLIP adapter weights
(NO third-party weights are bundled in this repo; obtain adapters from https://github.com/Mwxinnn/AA-CLIP).
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from asymclip.backbone import VanillaCLIPBlock, load_clip_backbone_arrays
from asymclip.data import MVTEC_TEX_CLASSES, SIDE, load_eval_dataset, load_mask_bin, preprocess_np
from asymclip.metrics import (
    PIXEL_FIELDS,
    class_metrics,
    combine_class_scores_np,
    image_fpr_at_tpr,
    image_metrics,
    prepare_region_weights,
)
from asymclip.selfref import SELFREF_DUAL_B, apply_bidirectional_selfref, compute_peer_sim, make_excl_mask, smooth_to_518


def _l2(x: torch.Tensor) -> torch.Tensor:
    return torch.linalg.norm(x, dim=-1, keepdim=True)


def _norm(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1, eps=1e-12)


def _adapted(x: torch.Tensor, w: torch.Tensor, ratio: float = 0.1) -> torch.Tensor:
    y = F.leaky_relu(x @ w.t(), negative_slope=0.01)
    return (1.0 - ratio) * x + ratio * (y * _l2(x) / _l2(y).clamp(min=1e-12))


def _load_adapter_dict(path: Path) -> dict[str, np.ndarray]:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return {k: np.asarray(z[k], dtype=np.float32) for k in z.files}
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        raw = raw["state_dict"]
    out = {}
    for k, v in raw.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().float().numpy()
        elif isinstance(v, dict):
            for sk, sv in v.items():
                if isinstance(sv, torch.Tensor):
                    out[f"{k}.{sk}"] = sv.detach().float().numpy()
    return out


class AACLIPVision:
    def __init__(self, backbone: dict[str, np.ndarray], adapters: dict[str, np.ndarray], device: torch.device):
        self.device = device
        self.patch = torch.as_tensor(backbone["visual.conv1.weight"], dtype=torch.float32, device=device)
        self.cls = torch.as_tensor(backbone["visual.class_embedding"], dtype=torch.float32, device=device)
        self.pos = torch.as_tensor(backbone["visual.positional_embedding"], dtype=torch.float32, device=device)
        self.pre_w = torch.as_tensor(backbone["visual.ln_pre.weight"], dtype=torch.float32, device=device)
        self.pre_b = torch.as_tensor(backbone["visual.ln_pre.bias"], dtype=torch.float32, device=device)
        self.post_w = torch.as_tensor(backbone["visual.ln_post.weight"], dtype=torch.float32, device=device)
        self.post_b = torch.as_tensor(backbone["visual.ln_post.bias"], dtype=torch.float32, device=device)
        self.blocks = [VanillaCLIPBlock(backbone, f"visual.transformer.resblocks.{i}", 1024, device) for i in range(24)]

        def _get(k1: str, k2: str) -> torch.Tensor:
            key = k1 if k1 in adapters else k2
            return torch.as_tensor(adapters[key], dtype=torch.float32, device=device)

        self.adapters = [_get(f"image_adapter.layer_adapters.{i}.fc.0.weight", f"layer_adapters.{i}.fc.0.weight") for i in range(6)]
        self.seg = [_get(f"image_adapter.seg_proj.{i}.fc.weight", f"seg_proj.{i}.fc.weight") for i in range(4)]
        self.det = _get("image_adapter.det_proj.fc.weight", "det_proj.fc.weight")

    @torch.no_grad()
    def __call__(self, image: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        b, _, h, w = image.shape
        d = self.patch.shape[0]
        tiles = image.reshape(b, 3, h // 14, 14, w // 14, 14).permute(0, 2, 4, 1, 3, 5)
        x = tiles.reshape(b, (h // 14) * (w // 14), -1) @ self.patch.reshape(d, -1).t()
        cls = self.cls.reshape(1, 1, d).expand(b, 1, d)
        x = F.layer_norm(torch.cat((cls, x), dim=1) + self.pos, (d,), self.pre_w, self.pre_b, eps=1e-5)
        levels = []
        patches = None
        for i, blk in enumerate(self.blocks):
            x = blk.forward_qkv(x)
            if i < 6:
                x = _adapted(x, self.adapters[i], 0.1)
            if (i + 1) % 6 == 0:
                patches = F.layer_norm(x[:, 1:, :], (d,), self.post_w, self.post_b, eps=1e-5)
                levels.append(_norm(patches @ self.seg[i // 6].t()))
        det = _norm(patches @ self.det.t()).mean(dim=1)
        return levels, det


class AACLIPText:
    def __init__(self, backbone: dict[str, np.ndarray], adapters: dict[str, np.ndarray], device: torch.device):
        self.device = device
        self.embed = torch.as_tensor(backbone["token_embedding.weight"], dtype=torch.float32, device=device)
        self.pos = torch.as_tensor(backbone["positional_embedding"], dtype=torch.float32, device=device)
        self.final_w = torch.as_tensor(backbone["ln_final.weight"], dtype=torch.float32, device=device)
        self.final_b = torch.as_tensor(backbone["ln_final.bias"], dtype=torch.float32, device=device)
        self.blocks = [VanillaCLIPBlock(backbone, f"transformer.resblocks.{i}", 768, device) for i in range(12)]
        self.mask = torch.triu(torch.full((77, 77), -torch.inf, dtype=torch.float32, device=device), diagonal=1)

        def _get(k1: str, k2: str) -> torch.Tensor:
            key = k1 if k1 in adapters else k2
            return torch.as_tensor(adapters[key], dtype=torch.float32, device=device)

        self.adapters = [_get(f"text_adapter.{i}.fc.0.weight", f"{i}.fc.0.weight") for i in range(3)]
        self.head = _get("text_adapter.3.fc.0.weight", "3.fc.0.weight")

    @torch.no_grad()
    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed[tokens] + self.pos
        for i, blk in enumerate(self.blocks):
            x = blk.forward_qkv(x, self.mask)
            if i < 3:
                x = _adapted(x, self.adapters[i], 0.1)
        x = F.layer_norm(x, (768,), self.final_w, self.final_b, eps=1e-5)
        eot = torch.argmax(tokens, dim=1)
        picked = x[torch.arange(tokens.shape[0], device=self.device), eot]
        return F.leaky_relu(picked @ self.head.t(), negative_slope=0.01)

    @torch.no_grad()
    def encode_class_anchor(self, norm_ids: np.ndarray, anom_ids: np.ndarray) -> torch.Tensor:
        cols = []
        for ids in (norm_ids, anom_ids):
            t = torch.as_tensor(ids, dtype=torch.long, device=self.device)
            cols.append(_norm(_norm(self(t)).mean(dim=0)))
        return torch.stack(cols, dim=-1)  # [768, 2]


@torch.no_grad()
def industrial_map_torch(
    levels: list[torch.Tensor],
    anchor: torch.Tensor,
    excl_r1: torch.Tensor,
    use_dual_b: bool = False,
) -> torch.Tensor:
    out = 0.0
    for patches in levels:
        b = patches.shape[0]
        logits = torch.matmul(patches, anchor) * 100.0  # [B, 1369, 2]
        score = (logits[:, :, 1] + 1.0 - logits[:, :, 0]) * 0.5  # [B, 1369]
        if use_dual_b:
            peer_sim = compute_peer_sim(patches, excl_r1, topk=SELFREF_DUAL_B["topk"], sim_temp=SELFREF_DUAL_B["sim_temp"])
            score = apply_bidirectional_selfref(
                score, peer_sim,
                alpha=SELFREF_DUAL_B["alpha"], delta=SELFREF_DUAL_B["delta"],
                beta=SELFREF_DUAL_B["beta"], gate_slope=SELFREF_DUAL_B["gate_slope"],
            )
        out = out + smooth_to_518(score.reshape(b, 1, 37, 37), side=SIDE, sigma=1.0)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate AA-CLIP under the unified 518x518 common-bilinear protocol")
    p.add_argument("--backbone", type=Path, required=True, help="518px backbone.npz or OpenAI ViT-L-14-336px.pt")
    p.add_argument("--adapter-pth", type=Path, default=None, help="Combined AA-CLIP checkpoint (.pth/.npz)")
    p.add_argument("--text-checkpoint", type=Path, default=None, help="Separate text adapter (.npz/.pth)")
    p.add_argument("--vision-checkpoint", type=Path, default=None, help="Separate vision adapter (.npz/.pth)")
    p.add_argument("--dataset", choices=("mvtec", "mpdd", "btad"), default="mvtec")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("runs/eval-aaclip"))
    p.add_argument("--dual-b", action="store_true", help="Enable optional zero-param bidirectional self-reference")
    p.add_argument("--classes", nargs="*", default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if args.adapter_pth is not None:
        text_ad = vis_ad = _load_adapter_dict(args.adapter_pth)
    elif args.text_checkpoint is not None and args.vision_checkpoint is not None:
        text_ad = _load_adapter_dict(args.text_checkpoint)
        vis_ad = _load_adapter_dict(args.vision_checkpoint)
    else:
        p.error("Provide either --adapter-pth OR both --text-checkpoint and --vision-checkpoint")

    device = torch.device(args.device)
    backbone = load_clip_backbone_arrays(args.backbone)
    rows_by_cls, tok_map = load_eval_dataset(args.dataset, args.data_root, classes=args.classes)

    text_net = AACLIPText(backbone, text_ad, device)
    vocab = {c: text_net.encode_class_anchor(*tok_map[c]) for c in sorted(rows_by_cls)}
    del text_net

    vis_net = AACLIPVision(backbone, vis_ad, device)
    excl_r1 = make_excl_mask(37, radius=1, device=device)

    results = []
    t0 = time.perf_counter()
    for cls in sorted(rows_by_cls):
        rows = rows_by_cls[cls]
        n = len(rows)
        lbls = np.array([int(r["anomaly"]) for r in rows], dtype=np.int32)
        m_bi = np.empty((n, SIDE, SIDE), dtype=bool)
        maps = np.empty((n, SIDE, SIDE), dtype=np.float32)
        dets = np.empty(n, dtype=np.float32)
        anc = vocab[cls]

        for s in range(0, n, args.batch_size):
            e = min(s + args.batch_size, n)
            imgs = []
            for k, r in enumerate(rows[s:e]):
                with Image.open(r["img_path"]) as im:
                    imgs.append(preprocess_np(im))
                m_bi[s + k] = load_mask_bin(r["mask_path"], r["anomaly"], size=SIDE, interp=Image.Resampling.BILINEAR)
            img_t = torch.as_tensor(np.stack(imgs, axis=0), dtype=torch.float32, device=device)
            levels, det = vis_net(img_t)
            maps[s:e] = industrial_map_torch(levels, anc, excl_r1, use_dual_b=args.dual_b).cpu().numpy()
            dets[s:e] = ((det @ anc)[:, 1] + 1.0).mul(0.5).cpu().numpy()

        nm_map, fi, hmax, d_norm = combine_class_scores_np(maps, dets)
        cm_bi = class_metrics(m_bi, nm_map, precomputed=prepare_region_weights(m_bi))
        im_m = image_metrics(lbls, fi)
        ifpr = image_fpr_at_tpr(lbls, fi)
        rec = {
            "class": cls,
            "type": ("TEX" if cls in MVTEC_TEX_CLASSES else "OBJ") if args.dataset == "mvtec" else "IND",
            **im_m,
            **ifpr,
            "det_only_auroc": image_metrics(lbls, d_norm)["image_auroc"],
            "heat_max_auroc": image_metrics(lbls, hmax)["image_auroc"],
            **{"common_" + k: cm_bi[k] for k in PIXEL_FIELDS},
        }
        results.append(rec)
        print(
            f"  [AA-CLIP{' +dual_b' if args.dual_b else ''} | {args.dataset}] {cls:16s} "
            f"AP={rec['common_pixel_ap']*100:5.2f} PRO={rec['common_pixel_aupro_030']*100:5.2f} "
            f"iAUC={rec['image_auroc']*100:5.2f} det={rec['det_only_auroc']*100:5.2f}",
            flush=True,
        )
        del m_bi, maps
        gc.collect()

    args.output.mkdir(parents=True, exist_ok=True)
    keys = ("common_pixel_ap", "common_pixel_aupro_030", "common_pixel_auroc", "image_auroc", "image_ap", "det_only_auroc", "img_fpr_at_tpr90", "img_fpr_at_tpr95")
    mean = {k: float(np.mean([r[k] for r in results])) for k in keys}
    (args.output / "summary.json").write_text(json.dumps({"method": "AA-CLIP", "dual_b": args.dual_b, "dataset": args.dataset, "elapsed_s": round(time.perf_counter() - t0, 2), "macro_mean": mean}, indent=2) + "\n", encoding="utf-8")
    with (args.output / "per_class.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"[AA-CLIP SUMMARY] AP={mean['common_pixel_ap']*100:.2f}% PRO={mean['common_pixel_aupro_030']*100:.2f}% pAUC={mean['common_pixel_auroc']*100:.2f}% iAUC={mean['image_auroc']*100:.2f}% det={mean['det_only_auroc']*100:.2f}%")


if __name__ == "__main__":
    main()
