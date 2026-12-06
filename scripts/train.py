"""Train AsymCLIP v2 (or the R1–R4 mechanistic ablation ladder) on VisA 12-class or MVTec 15-class in PyTorch.

Extracts 100% frozen CLIP ViT-L/14@518 dual-path features once (into optional `--cache-dir` or RAM),
trains the lightweight head in exact IEEE-FP32 (TF32 disabled for reproducibility) with the train-only
3x3 local-contrast gate (`+4,096` params), strips the gate upon export (`B-off`), and saves exact
12-key FP32 deployment checkpoints (`.pt` and cross-framework Ascend/MindSpore `.npz`, 3,538,960 params).
"""
from __future__ import annotations

import argparse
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
from asymclip.data import load_eval_dataset, load_mask_bin, load_visa_train_rows, preprocess_np
from asymclip.losses import TRAIN_SIDE, asymclip_loss
from asymclip.model import VERDICT_CONFIGS, build_asymclip, save_checkpoint
from asymclip.selfref import make_excl_mask

LADDER_ORDER = ("R1_qkv4_only", "R2_sdp_plus", "R3_unbounded_dual", "R4_asym_bounded", "AsymCLIP_v2")


def extract_or_load_source_features(
    backbone_path: Path,
    source: str,
    source_root: Path,
    device: torch.device,
    extract_bs: int = 8,
    cache_dir: Path | None = None,
    split_csv: Path | None = None,
):
    """Extract frozen dual-path CLIP features once (~26.4 GB fp16 for VisA 2,162 imgs; ~21.1 GB for MVTec 1,725)."""
    if cache_dir is not None and (cache_dir / "meta.json").exists():
        meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
        print(f"[EXTRACT] Loading cached {source} features ({meta['n']} imgs) from {cache_dir}", flush=True)
        return (
            np.load(cache_dir / "qkv4.npy", mmap_mode="r"),
            np.load(cache_dir / "vv24.npy", mmap_mode="r"),
            np.load(cache_dir / "cls.npy"),
            np.load(cache_dir / "unique_anc.npy"),
            np.load(cache_dir / "cids.npy"),
            np.load(cache_dir / "lbl.npy"),
            np.load(cache_dir / "mk.npy"),
            meta["classes"],
        )

    if source == "visa":
        rows_by_cls, tok_map = load_visa_train_rows(source_root, split_csv=split_csv)
    else:
        rows_by_cls, tok_map = load_eval_dataset(source, source_root)

    classes = sorted(rows_by_cls)
    all_rows = [(ci, c, r) for ci, c in enumerate(classes) for r in rows_by_cls[c]]
    n = len(all_rows)
    if n == 0:
        raise RuntimeError(f"No {source} images found under {source_root}")

    t0 = time.perf_counter()
    backbone = load_clip_backbone_arrays(backbone_path)
    text_net = VanillaCLIPText(backbone, device)
    unique_anc = np.empty((len(classes), 768, 2), dtype=np.float32)
    for ci, cls in enumerate(classes):
        norm_ids, anom_ids = tok_map[cls]
        unique_anc[ci] = text_net.encode_class_anchor(norm_ids, anom_ids).cpu().numpy()
    del text_net

    vis_net = VanillaCLIPVisionDual(backbone, device, vv_start_layer=6)
    print(f"[EXTRACT] {source}: {n} imgs across {len(classes)} classes (~{n * 12.5 / 1024:.1f} GB fp16)...", flush=True)

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        qkv4_arr = np.lib.format.open_memmap(cache_dir / "qkv4.npy", mode="w+", dtype=np.float16, shape=(n, 4, 1369, 1024))
        vv24_arr = np.lib.format.open_memmap(cache_dir / "vv24.npy", mode="w+", dtype=np.float16, shape=(n, 1369, 768))
    else:
        qkv4_arr = np.empty((n, 4, 1369, 1024), dtype=np.float16)
        vv24_arr = np.empty((n, 1369, 768), dtype=np.float16)

    cls_arr = np.empty((n, 768), dtype=np.float32)
    cids = np.empty((n,), dtype=np.int32)
    lbls = np.empty((n,), dtype=np.int64)
    mks = np.zeros((n, 1, TRAIN_SIDE, TRAIN_SIDE), dtype=np.uint8)

    for s in range(0, n, extract_bs):
        e = min(s + extract_bs, n)
        imgs = []
        for k, (ci, _, row) in enumerate(all_rows[s:e]):
            idx = s + k
            with Image.open(row["img_path"]) as im:
                imgs.append(preprocess_np(im))
            lb = int(row["anomaly"])
            cids[idx] = ci
            lbls[idx] = lb
            if lb and row["mask_path"] is not None:
                mks[idx, 0] = load_mask_bin(row["mask_path"], lb, size=TRAIN_SIDE, interp=Image.Resampling.NEAREST).astype(np.uint8)
        img_t = torch.as_tensor(np.stack(imgs, axis=0), dtype=torch.float32, device=device)
        q4, v24, c7 = vis_net(img_t)
        qkv4_arr[s:e] = q4.cpu().numpy().astype(np.float16)
        vv24_arr[s:e] = v24.cpu().numpy().astype(np.float16)
        cls_arr[s:e] = c7.cpu().numpy().astype(np.float32)
        if e == n or ((s // extract_bs) + 1) % 25 == 0:
            print(f"  extracted {e:4d}/{n} ({time.perf_counter() - t0:.1f}s)", flush=True)

    del vis_net, backbone
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if cache_dir is not None:
        qkv4_arr.flush()
        vv24_arr.flush()
        np.save(cache_dir / "cls.npy", cls_arr)
        np.save(cache_dir / "unique_anc.npy", unique_anc)
        np.save(cache_dir / "cids.npy", cids)
        np.save(cache_dir / "lbl.npy", lbls)
        np.save(cache_dir / "mk.npy", mks)
        (cache_dir / "meta.json").write_text(json.dumps({"source": source, "classes": classes, "n": n}) + "\n", encoding="utf-8")
        print(f"[EXTRACT] Saved feature cache to {cache_dir}", flush=True)

    return qkv4_arr, vv24_arr, cls_arr, unique_anc, cids, lbls, mks, classes


def train_variants(
    variants: list[str],
    source: str,
    features,
    out_dir: Path,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 32,
    micro_batch_size: int = 16,
    lr: float = 2e-3,
    weight_decay: float = 2e-2,
    seed: int = 111,
) -> None:
    qkv4_arr, vv24_arr, cls_arr, unique_anc, cids, lbls, mks, classes = features
    n = len(lbls)
    out_dir.mkdir(parents=True, exist_ok=True)
    excl_r1 = make_excl_mask(37, radius=1, device=device)

    models, opts, scheds = {}, {}, {}
    for v in variants:
        torch.manual_seed(seed)
        mdl = build_asymclip(v, seed=seed).to(device)
        mdl.train()
        opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)
        models[v], opts[v], scheds[v] = mdl, opt, sched
        print(
            f"[TRAIN] {v:20s}: train={mdl.num_trainable_params():,} params | "
            f"deploy={mdl.num_deploy_params():,} params ({mdl.num_deploy_params()/1e6:.3f}M)",
            flush=True,
        )

    rng = np.random.default_rng(seed)
    accum_steps = max(1, batch_size // micro_batch_size)
    t0 = time.perf_counter()

    for ep in range(epochs):
        order = rng.permutation(n)
        ep_losses = {v: [] for v in variants}
        for v in variants:
            opts[v].zero_grad()
        step_in_accum = 0
        for s in range(0, n, micro_batch_size):
            idx = order[s : s + micro_batch_size]
            q4 = torch.as_tensor(np.asarray(qkv4_arr[idx]), device=device).float()
            v24 = torch.as_tensor(np.asarray(vv24_arr[idx]), device=device).float()
            c7 = torch.as_tensor(cls_arr[idx], dtype=torch.float32, device=device)
            ab = torch.as_tensor(unique_anc[cids[idx]], dtype=torch.float32, device=device)
            mk = torch.as_tensor(mks[idx], device=device).float()
            lb = torch.as_tensor(lbls[idx], dtype=torch.long, device=device)

            for v in variants:
                loss = asymclip_loss(models[v], q4, v24, c7, ab, mk, lb, excl_r1=excl_r1)
                (loss / accum_steps).backward()
                ep_losses[v].append(float(loss.item()))
                del loss

            step_in_accum += 1
            if step_in_accum >= accum_steps:
                for v in variants:
                    torch.nn.utils.clip_grad_norm_(models[v].parameters(), max_norm=2.0)
                    opts[v].step()
                    opts[v].zero_grad()
                step_in_accum = 0

        if step_in_accum > 0:
            for v in variants:
                torch.nn.utils.clip_grad_norm_(models[v].parameters(), max_norm=2.0)
                opts[v].step()
                opts[v].zero_grad()

        for v in variants:
            scheds[v].step()

        loss_str = " | ".join(f"{v}={np.mean(ep_losses[v]):.4f}" for v in variants)
        print(f"  [ep {ep + 1:2d}/{epochs}] {loss_str} ({time.perf_counter() - t0:.1f}s)", flush=True)

    elapsed = time.perf_counter() - t0
    for v in variants:
        mdl = models[v]
        mdl.eval()
        stem = f"AsymCLIP_v2_fullsource_{source}_s{seed}" if v in ("AsymCLIP", "AsymCLIP_v2") else f"{v}_{source}_s{seed}"
        pt_path = out_dir / f"{stem}.pt"
        npz_path = out_dir / f"{stem}.npz"
        save_checkpoint(
            mdl,
            pt_path,
            extra_meta={"variant": v, "source": source, "classes": classes, "seed": seed, "train_time_s": round(elapsed, 2)},
            strip_train_gate=True,
        )
        save_checkpoint(mdl, npz_path, strip_train_gate=True)
        w = torch.softmax(mdl.base_alpha, dim=-1).detach().cpu().numpy().round(3).tolist()
        print(f"[SAVED 12-key deploy] {pt_path} & {npz_path} | stream_weights={w}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Train AsymCLIP v2 (or R1-R4 mechanistic ablation) on VisA or MVTec")
    p.add_argument("--backbone", type=Path, required=True, help="Path to backbone_518.npz or OpenAI ViT-L-14-336px.pt")
    p.add_argument("--source", choices=("visa", "mvtec"), default="visa", help="Training source dataset (default: visa)")
    p.add_argument("--visa-root", type=Path, default=None, help="Root directory for source dataset (VisA or data root with meta_mvtec.json)")
    p.add_argument("--source-root", type=Path, default=None, help="Alias for --visa-root (supports visa or mvtec)")
    p.add_argument("--split-csv", type=Path, default=None, help="Optional explicit path to VisA 1cls.csv")
    p.add_argument("--cache-dir", type=Path, default=None, help="Optional directory to cache fp16 extracted features")
    p.add_argument("--output", type=Path, default=Path("runs/asymclip-v2-train"), help="Output directory for checkpoints")
    p.add_argument(
        "--variant",
        choices=("AsymCLIP",) + LADDER_ORDER + ("all-ladder",),
        default="AsymCLIP_v2",
        help="Model variant to train (default: AsymCLIP_v2; use all-ladder for R1->R4->v2 ablation)",
    )
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--micro-batch-size", type=int, default=16)
    p.add_argument("--extract-batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=2e-2)
    p.add_argument("--seed", type=int, default=111)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    source_root = args.source_root or args.visa_root
    if source_root is None:
        p.error("Provide --source-root (or --visa-root)")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)

    variants = list(LADDER_ORDER) if args.variant == "all-ladder" else [args.variant]
    features = extract_or_load_source_features(
        args.backbone,
        args.source,
        source_root,
        device=device,
        extract_bs=args.extract_batch_size,
        cache_dir=args.cache_dir,
        split_csv=args.split_csv,
    )
    train_variants(
        variants=variants,
        source=args.source,
        features=features,
        out_dir=args.output,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
