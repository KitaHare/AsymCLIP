"""Unified 518x518 Zero-Shot Anomaly Detection Metrics (Zero scikit-learn Dependency).

Implements exact tie-aware:
  - Image-level: AUROC, AP, FPR@90%TPR, FPR@95%TPR (offline class-normalized)
  - Pixel-level: Pixel AP, Exact AUPRO@0.30 (8-connected components), VCP-200 AUPRO,
                 Pixel AUROC, Pixel FPR@90%TPR, Normal-Image Pixel FPR@90%TPR
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label

PIXEL_FIELDS = ("pixel_auroc", "pixel_ap", "pixel_aupro_030", "pixel_aupro_vcp200")


def combine_class_scores_np(
    maps: np.ndarray,
    dets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Offline class-level min-max normalization + 1:1 image fusion (matching AA-CLIP industrial protocol).

    Note: Because normalization uses per-class test min/max, downstream `FPR@90/95` values are
    offline comparison metrics rather than fixed production deployment thresholds.
    """
    lo, hi = float(maps.min()), float(maps.max())
    nm_map = (maps - lo) / (hi - lo) if hi > lo else np.zeros_like(maps, dtype=np.float32)
    hmax = nm_map.max(axis=(1, 2))
    d_lo, d_hi = float(dets.min()), float(dets.max())
    d_norm = (dets - d_lo) / (d_hi - d_lo) if d_hi > d_lo else np.zeros_like(dets, dtype=np.float32)
    fused_img = 0.5 * (d_norm + hmax)
    return nm_map.astype(np.float32), fused_img.astype(np.float32), hmax.astype(np.float32), d_norm.astype(np.float32)


def image_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Tie-aware binary image AUROC and AP."""
    y = np.asarray(labels, dtype=bool).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.shape != s.shape or y.ndim != 1 or not np.isfinite(s).all():
        raise ValueError("Expected matching 1-D finite image labels and scores")
    num_pos = int(y.sum())
    num_neg = y.size - num_pos
    if not min(num_pos, num_neg):
        raise ValueError("Class needs both normal and anomalous images")
    order = np.argsort(s)[::-1]
    ranked = s[order]
    ends = np.r_[np.flatnonzero(ranked[1:] != ranked[:-1]), len(ranked) - 1]
    tp = np.r_[0, np.cumsum(y[order], dtype=np.int64)[ends]]
    fp = np.r_[0, ends + 1] - tp
    tpr = tp / num_pos
    fpr = fp / num_neg
    trap = getattr(np, "trapezoid", None) or np.trapz
    auroc = float(trap(tpr, fpr))
    ap = float(np.sum(np.diff(tpr) * tp[1:] / (tp[1:] + fp[1:])))
    return {"image_auroc": auroc, "image_ap": ap}


def image_fpr_at_tpr(
    labels: np.ndarray,
    scores: np.ndarray,
    targets: tuple[float, ...] = (0.90, 0.95),
) -> dict[str, float]:
    """Exact tie-aware ROC FPR on normal images at fixed defect recall (TPR)."""
    y = np.asarray(labels, dtype=bool).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    order = np.argsort(s)[::-1]
    ranked = s[order]
    ends = np.r_[np.flatnonzero(ranked[1:] != ranked[:-1]), len(ranked) - 1]
    tp = np.r_[0, np.cumsum(y[order], dtype=np.int64)[ends]]
    fp = np.r_[0, ends + 1] - tp
    tpr = tp / max(int(y.sum()), 1)
    fpr = fp / max(y.size - int(y.sum()), 1)
    return {f"img_fpr_at_tpr{int(round(t * 100))}": float(np.interp(t, tpr, fpr)) for t in targets}


def pixel_fpr_at_tpr(
    masks: np.ndarray,
    maps: np.ndarray,
    img_labels: np.ndarray,
    target_tpr: float = 0.90,
) -> dict[str, float]:
    """Pixel-level FPR (all negative pixels & normal-image pixels only) at fixed defect pixel recall."""
    m = np.asarray(masks, dtype=bool)
    s = np.asarray(maps, dtype=np.float32)
    y = np.asarray(img_labels, dtype=bool).ravel()
    pos_scores = s[m]
    if pos_scores.size == 0:
        return {"pix_fpr_at_tpr90": float("nan"), "norm_pix_fpr_at_tpr90": float("nan")}
    tau = float(np.quantile(pos_scores, 1.0 - target_tpr, method="lower"))
    neg_all = s[~m]
    norm_imgs = s[~y]
    return {
        "pix_fpr_at_tpr90": float((neg_all >= tau).mean()) if neg_all.size > 0 else float("nan"),
        "norm_pix_fpr_at_tpr90": float((norm_imgs >= tau).mean()) if norm_imgs.size > 0 else float("nan"),
    }


def normal_fp_stats(labels: np.ndarray, heatmaps: np.ndarray, image_scores: np.ndarray | None = None) -> dict[str, float]:
    """Summary statistics of normalized heatmap activation on normal images."""
    y = np.asarray(labels, dtype=bool).ravel()
    maps = np.asarray(heatmaps, dtype=np.float32)
    normal_maps = maps[~y]
    per_img_max = normal_maps.max(axis=(1, 2))
    out = {
        "normal_images": int((~y).sum()),
        "anomaly_images": int(y.sum()),
        "normal_map_mean": float(normal_maps.mean()),
        "normal_map_p99": float(np.percentile(normal_maps, 99)),
        "normal_map_max_mean": float(per_img_max.mean()),
        "normal_map_max_p95": float(np.percentile(per_img_max, 95)),
    }
    if image_scores is not None:
        s = np.asarray(image_scores, dtype=np.float32).ravel()
        out["normal_img_score_mean"] = float(s[~y].mean())
        out["anomaly_img_score_mean"] = float(s[y].mean()) if y.any() else float("nan")
    return out


def compute_z_sep(maps: np.ndarray, masks: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Foreground-to-background and defect-to-normal-image z-score separation."""
    anom_idx = np.where(labels != 0)[0]
    norm_idx = np.where(labels == 0)[0]
    zs = []
    for i in anom_idx:
        mk = masks[i]
        if mk.any() and (~mk).any():
            bg = maps[i][~mk]
            zs.append(float((maps[i][mk].mean() - bg.mean()) / max(float(bg.std()), 1e-6)))
    fz = float(np.mean(zs)) if zs else 0.0
    norm_vals = maps[norm_idx]
    anom_gt = maps[anom_idx][masks[anom_idx]]
    nz = float((anom_gt.mean() - norm_vals.mean()) / max(float(norm_vals.std()), 1e-6)) if (norm_vals.size and anom_gt.size) else 0.0
    return fz, nz


def prepare_region_weights(masks: np.ndarray):
    """Precompute 8-connected-component inverse-area weights once per class mask array."""
    masks = np.asarray(masks, dtype=bool)
    if masks.ndim != 3:
        raise ValueError("Expected [image, height, width] boolean masks")
    num_pos = int(masks.sum())
    num_neg = masks.size - num_pos
    if not min(num_neg, num_pos):
        raise ValueError("Class needs both positive and negative pixels")
    weights = np.zeros(masks.shape, dtype=np.float32)
    nregions = 0
    struct = np.ones((3, 3), dtype=bool)
    for i, mask in enumerate(masks):
        if not mask.any():
            continue
        ids, n = label(mask, structure=struct)
        if n:
            nregions += n
            areas = np.bincount(ids.ravel(), minlength=n + 1)
            inv = np.zeros(n + 1, dtype=np.float32)
            inv[1:] = 1.0 / areas[1:]
            weights[i] = inv[ids]
    return masks, weights, nregions, num_pos, num_neg


def class_metrics(masks: np.ndarray, scores: np.ndarray, precomputed=None) -> dict[str, float | int | None]:
    """Exact Pixel AUROC, Pixel AP, Exact AUPRO@0.30, and 200-threshold VCP-style AUPRO."""
    scores = np.asarray(scores, dtype=np.float32)
    if precomputed is None:
        masks, weights, nregions, num_pos, num_neg = prepare_region_weights(masks)
    else:
        masks, weights, nregions, num_pos, num_neg = precomputed
    if masks.shape != scores.shape or scores.ndim != 3 or not np.isfinite(scores).all():
        raise ValueError("Expected matching finite [image, height, width] arrays")

    s = scores.ravel()
    asc = np.argsort(s, kind="quicksort")
    order = asc[::-1]
    ranked = s[order]
    ends = np.r_[np.flatnonzero(ranked[1:] != ranked[:-1]), len(ranked) - 1]
    tp = np.r_[0, np.cumsum(masks.ravel()[order], dtype=np.int64)[ends]]
    fp = np.r_[0, ends + 1] - tp
    fpr = fp / num_neg
    tpr = tp / num_pos
    pro = np.r_[0.0, np.cumsum(weights.ravel()[order], dtype=np.float64)[ends] / nregions]
    trap = getattr(np, "trapezoid", None) or np.trapz
    cap = 0.30
    right = np.searchsorted(fpr, cap, side="right")
    boundary = np.interp(cap, fpr[right - 1 : right + 1], pro[right - 1 : right + 1])
    exact = trap(np.r_[pro[:right], boundary], np.r_[fpr[:right], cap]) / cap

    paper = None
    lo, hi = ranked[-1], ranked[0]
    if hi > lo:
        levels = (ranked[ends][::-1] - lo) / (hi - lo)
        thresholds = np.arange(0.0, 1.0, 1.0 / 200)
        group = len(ends) - np.searchsorted(levels, thresholds.astype(np.float32), side="right")
        x, y = fpr[group[::-1]], pro[group[::-1]]
        keep = x < cap
        x, y = x[keep], y[keep]
        if x.size > 1 and x[-1] > x[0]:
            paper = float(trap(y, x) / (x[-1] - x[0]))
    return {
        "pixel_auroc": float(trap(tpr, fpr)),
        "pixel_ap": float(np.sum(np.diff(tpr) * tp[1:] / (tp[1:] + fp[1:]))),
        "pixel_aupro_030": float(exact),
        "pixel_aupro_vcp200": paper,
        "images": len(masks),
        "regions": nregions,
    }
