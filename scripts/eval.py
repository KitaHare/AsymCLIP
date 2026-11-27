"""Evaluate AsymCLIP (.pt or Ascend .npz checkpoint) on MVTec AD, MPDD, or BTAD in PyTorch.

Reports `raw_s07` (pure model, dual_b OFF — PRIMARY) and `db_s07` (+ zero-param dual_b)
strictly separately under the unified 518x518 common-bilinear mask protocol.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from asymclip.backbone import VanillaCLIPText, VanillaCLIPVisionDual, load_clip_backbone_arrays
from asymclip.data import MVTEC_TEX_CLASSES, SIDE, load_eval_dataset, load_mask_bin, preprocess_np
from asymclip.metrics import (
    PIXEL_FIELDS,
    class_metrics,
    combine_class_scores_np,
    compute_z_sep,
    image_fpr_at_tpr,
    image_metrics,
    normal_fp_stats,
    pixel_fpr_at_tpr,
    prepare_region_weights,
)
from asymclip.model import VERDICT_CONFIGS, load_checkpoint
from asymclip.selfref import make_excl_mask

SUMMARY_FIELDS = (
    "common_pixel_ap", "common_pixel_aupro_030", "common_pixel_auroc",
    "image_auroc", "image_ap", "det_only_auroc", "heat_max_auroc",
    "img_fpr_at_tpr90", "img_fpr_at_tpr95", "pix_fpr_at_tpr90", "norm_pix_fpr_at_tpr90",
    "normal_map_mean", "normal_map_p99", "fused_z_sep", "norm_z_sep",
)


def evaluate_dataset(
    dataset: str,
    backbone_path: Path,
    checkpoint_path: Path,
    data_root: Path,
    out_dir: Path,
    device: torch.device,
    variant: str | None = None,
    classes: list[str] | None = None,
    batch_size: int = 16,
    sigma: float = 0.7,
) -> dict:
    rows_by_cls, tok_map = load_eval_dataset(dataset, data_root, classes=classes)
    model = load_checkpoint(checkpoint_path, device=device, variant=variant)
    excl_r1 = make_excl_mask(37, radius=1, device=device)

    backbone = load_clip_backbone_arrays(backbone_path)
    text_net = VanillaCLIPText(backbone, device)
    vocab, seps = {}, {}
    for cls in sorted(rows_by_cls):
        anc = text_net.encode_class_anchor(*tok_map[cls])
        vocab[cls] = anc
        seps[cls] = float(torch.norm(anc[:, 1] - anc[:, 0]).item())
    del text_net

    vis_net = VanillaCLIPVisionDual(backbone, device, vv_start_layer=6)
    modes = ("raw_s07", "db_s07")
    per_mode = {m: [] for m in modes}
    dpam_cos_acc, det_cos_acc, max_sep_err, n_tot = 0.0, 0.0, 0.0, 0
    t0 = time.perf_counter()

    for cls in sorted(rows_by_cls):
        rows = rows_by_cls[cls]
        n = len(rows)
        lbls = np.array([int(r["anomaly"]) for r in rows], dtype=np.int32)
        m_bi = np.empty((n, SIDE, SIDE), dtype=bool)
        maps = {m: np.empty((n, SIDE, SIDE), dtype=np.float32) for m in modes}
        dets = np.empty(n, dtype=np.float32)
        anc_base = vocab[cls]
        sep0 = seps[cls]
        c_dpam, c_det, c_sep_err = 0.0, 0.0, 0.0
        t_c = time.perf_counter()

        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            b = e - s
            imgs = []
            for k, r in enumerate(rows[s:e]):
                with Image.open(r["img_path"]) as im:
                    imgs.append(preprocess_np(im))
                m_bi[s + k] = load_mask_bin(r["mask_path"], r["anomaly"], size=SIDE, interp=Image.Resampling.BILINEAR)
            img_t = torch.as_tensor(np.stack(imgs, axis=0), dtype=torch.float32, device=device)
            qkv4_b, vv24_b, cls_b = vis_net(img_t)
            anc_b = anc_base[None, :, :].expand(b, -1, -1)
            out = model.predict_maps_and_det(qkv4_b, vv24_b, cls_b, anc_b, excl_r1=excl_r1, sigma=sigma, compute_dual_b=True)

            if out["dpam_feat"] is not None:
                c_dpam += float((out["dpam_feat"] * vv24_b).sum(dim=-1).mean().item()) * b
            c_det += float((out["det_feat"] * cls_b).sum(dim=-1).mean().item()) * b
            for a_cur in list(out["stream_ancs"]) + [out["det_anc"]]:
                sc = torch.norm(a_cur[:, :, 1] - a_cur[:, :, 0], dim=1)
                c_sep_err = max(c_sep_err, float(((sc / max(sep0, 1e-6)) - 1.0).abs().max().item()))

            dets[s:e] = out["det_score"].cpu().numpy()
            maps["raw_s07"][s:e] = out["raw_map"].cpu().numpy()
            maps["db_s07"][s:e] = out["db_map"].cpu().numpy()

        dpam_cos_acc += c_dpam
        det_cos_acc += c_det
        max_sep_err = max(max_sep_err, c_sep_err)
        n_tot += n

        pre_bi = prepare_region_weights(m_bi)
        cls_res = {}
        for m in modes:
            nm_map, fi, hmax, d_norm = combine_class_scores_np(maps[m], dets)
            cm_bi = class_metrics(m_bi, nm_map, precomputed=pre_bi)
            im_m = image_metrics(lbls, fi)
            ifpr = image_fpr_at_tpr(lbls, fi, targets=(0.90, 0.95))
            pfpr = pixel_fpr_at_tpr(m_bi, nm_map, lbls, target_tpr=0.90)
            fp = normal_fp_stats(lbls, nm_map, fi)
            fz, nz = compute_z_sep(nm_map, m_bi, lbls)
            rec = {
                "class": cls,
                "type": ("TEX" if cls in MVTEC_TEX_CLASSES else "OBJ") if dataset.lower() == "mvtec" else "IND",
                "sep0": sep0,
                **im_m,
                **ifpr,
                **pfpr,
                "det_only_auroc": image_metrics(lbls, d_norm)["image_auroc"],
                "heat_max_auroc": image_metrics(lbls, hmax)["image_auroc"],
                "normal_map_mean": fp["normal_map_mean"],
                "normal_map_p99": fp["normal_map_p99"],
                "fused_z_sep": fz,
                "norm_z_sep": nz,
            }
            rec.update({"common_" + k: cm_bi[k] for k in PIXEL_FIELDS})
            cls_res[m] = rec
            per_mode[m].append(rec)

        r_raw, r_db = cls_res["raw_s07"], cls_res["db_s07"]
        print(
            f"  [{dataset}] {cls:18s} ({n:3d}, {time.perf_counter() - t_c:4.1f}s) | "
            f"raw_s07: AP={r_raw['common_pixel_ap']*100:5.2f} PRO={r_raw['common_pixel_aupro_030']*100:5.2f} "
            f"iAUC={r_raw['image_auroc']*100:5.2f} FPR95={r_raw['img_fpr_at_tpr95']*100:5.1f} | "
            f"db_s07: AP={r_db['common_pixel_ap']*100:5.2f} PRO={r_db['common_pixel_aupro_030']*100:5.2f} "
            f"iAUC={r_db['image_auroc']*100:5.2f}",
            flush=True,
        )
        del m_bi, maps, pre_bi
        gc.collect()

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "checkpoint": str(checkpoint_path.name),
        "dataset": dataset,
        "classes": len(rows_by_cls),
        "images": n_tot,
        "params": model.num_trainable_params(),
        "dpam_cos": (dpam_cos_acc / max(n_tot, 1)) if model.use_dpam_l24 else None,
        "det_cos": det_cos_acc / max(n_tot, 1),
        "max_unseen_sep_err": max_sep_err,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "modes": {},
    }
    for m in modes:
        rows = per_mode[m]
        summary["modes"][m] = {k: float(np.mean([r[k] for r in rows])) for k in SUMMARY_FIELDS}
        if dataset.lower() == "mvtec" and any(r["type"] == "TEX" for r in rows) and any(r["type"] == "OBJ" for r in rows):
            summary["modes"][m + "_tex"] = {k: float(np.mean([r[k] for r in rows if r["type"] == "TEX"])) for k in SUMMARY_FIELDS}
            summary["modes"][m + "_obj"] = {k: float(np.mean([r[k] for r in rows if r["type"] == "OBJ"])) for k in SUMMARY_FIELDS}
        with (out_dir / f"per_class_{m}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for m in modes:
        s_m = summary["modes"][m]
        print(
            f"[SUMMARY {dataset.upper()} | {m:7s}] AP={s_m['common_pixel_ap']*100:.2f}% "
            f"PRO={s_m['common_pixel_aupro_030']*100:.2f}% pAUC={s_m['common_pixel_auroc']*100:.2f}% "
            f"iAUC={s_m['image_auroc']*100:.2f}% det={s_m['det_only_auroc']*100:.2f}% "
            f"FPR95={s_m['img_fpr_at_tpr95']*100:.2f}%",
            flush=True,
        )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate AsymCLIP checkpoint (.pt or .npz) on ZSAD benchmarks")
    p.add_argument("--backbone", type=Path, required=True, help="Path to backbone_518.npz or ViT-L-14-336px.pt")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to asymclip_visa12_*.pt or *.npz")
    p.add_argument("--dataset", choices=("mvtec", "mpdd", "btad"), default="mvtec")
    p.add_argument("--data-root", type=Path, required=True, help="Directory containing meta_{dataset}.json and images")
    p.add_argument("--output", type=Path, default=Path("runs/asymclip-eval"))
    p.add_argument("--variant", choices=sorted(VERDICT_CONFIGS), default=None, help="Explicit variant when loading .npz")
    p.add_argument("--classes", nargs="*", default=None, help="Optional subset of classes (e.g. carpet bottle)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--sigma", type=float, default=0.7)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    evaluate_dataset(
        dataset=args.dataset,
        backbone_path=args.backbone,
        checkpoint_path=args.checkpoint,
        data_root=args.data_root,
        out_dir=args.output,
        device=torch.device(args.device),
        variant=args.variant,
        classes=args.classes,
        batch_size=args.batch_size,
        sigma=args.sigma,
    )


if __name__ == "__main__":
    main()
