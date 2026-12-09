"""Native MindSpore 2.7.2 / Huawei Ascend 910B4 Training & Evaluation CLI for AsymCLIP v2.

Zero PyTorch dependency required at runtime (consumes `backbone_518.npz` + `asymclip.data` / `asymclip.metrics`).
Trains with the bounded 3x3 train-only local-contrast gate (`use_train_gate=True`) and exports the stripped
12-key FP32 deployment checkpoint (`3,538,960` params, 14.16 MB). Evaluates `raw_s07` (primary),
`sr_red_only` (optional Q50), and `db_s07` (optional dual_b) in exact IEEE-FP32 (HF32 disabled).
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import mindspore as ms
from mindspore import ops

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ascend_ms.asymclip_ms import (
    AsymCLIPMS,
    VanillaCLIPTextMS,
    VanillaCLIPVisionDualMS,
    _log_softmax,
    _logsumexp,
    compute_asymclip_maps_ms,
    normalized,
    stable_logprob_2class_seg_loss_ms,
)
from asymclip.data import MVTEC_TEX_CLASSES, SIDE, load_eval_dataset, load_mask_bin, load_visa_train_rows, preprocess_np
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

TRAIN_SIDE = 148
SUMMARY_FIELDS = (
    "common_pixel_ap", "common_pixel_aupro_030", "common_pixel_auroc",
    "image_auroc", "image_ap", "det_only_auroc", "heat_max_auroc",
    "img_fpr_at_tpr90", "img_fpr_at_tpr95", "pix_fpr_at_tpr90", "norm_pix_fpr_at_tpr90",
    "normal_map_mean", "normal_map_p99", "fused_z_sep", "norm_z_sep",
)


def configure_device(device: str, seed: int) -> None:
    ms.set_device(device)
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_seed(seed)
    if device == "Ascend":
        precision = ms.device_context.ascend.op_precision
        precision.precision_mode("must_keep_origin_dtype")
        precision.matmul_allow_hf32(False)
        precision.conv_allow_hf32(False)


def atomic_npz(dest: Path, arrays: dict[str, np.ndarray]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".writing.npz")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(dest)


class ExactAdamW:
    """Bit-exact PyTorch-equivalent decoupled AdamW with (1-beta1^t, 1-beta2^t) bias correction."""

    def __init__(self, params, weight_decay: float = 2e-2, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.params = list(params)
        self.wd = float(weight_decay)
        self.b1 = float(beta1)
        self.b2 = float(beta2)
        self.eps = float(eps)
        self.step_num = 0
        self.m = [ops.zeros_like(p) for p in self.params]
        self.v = [ops.zeros_like(p) for p in self.params]

    def step(self, grads, lr_now: float) -> None:
        self.step_num += 1
        bc1 = 1.0 - (self.b1 ** self.step_num)
        bc2 = 1.0 - (self.b2 ** self.step_num)
        step_size = float(lr_now) / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
        decay_factor = 1.0 - float(lr_now) * self.wd
        for i, (p, g) in enumerate(zip(self.params, grads)):
            m_i = self.b1 * self.m[i] + (1.0 - self.b1) * g
            v_i = self.b2 * self.v[i] + (1.0 - self.b2) * (g * g)
            self.m[i] = m_i
            self.v[i] = v_i
            denom = ops.sqrt(v_i) * inv_sqrt_bc2 + self.eps
            p.set_data(p * decay_factor - step_size * (m_i / denom))


def step_train(
    backbone_path: Path,
    visa_root: Path,
    ckpt_out: Path,
    cache_dir: Path | None = None,
    epochs: int = 12,
    batch_size: int = 32,
    extract_bs: int = 16,
    lr: float = 2e-3,
    weight_decay: float = 2e-2,
    seed: int = 111,
    bounded: bool = True,
    train_gate: bool = True,
) -> None:
    t0 = time.perf_counter()
    config_path = ckpt_out.with_suffix(".config.json")
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    if ckpt_out.exists():
        raise FileExistsError(f"Choose a new checkpoint path: {ckpt_out}")
    with config_path.open("x", encoding="utf-8") as f:
        json.dump({"bounded": bounded, "train_gate": train_gate, "seed": seed}, f)
    if cache_dir is not None and (cache_dir / "meta.json").exists():
        meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
        all_qkv4 = np.load(cache_dir / "qkv4.npy")
        all_vv24 = np.load(cache_dir / "vv24.npy")
        all_cls = np.load(cache_dir / "cls.npy")
        unique_anc = np.load(cache_dir / "unique_anc.npy")
        all_cids = np.load(cache_dir / "cids.npy")
        all_lbl = np.load(cache_dir / "lbl.npy")
        all_mk = np.load(cache_dir / "mk.npy")
        classes = meta["classes"]
    else:
        rows_by_cls, tok_map = load_visa_train_rows(visa_root)
        classes = sorted(rows_by_cls)
        all_rows = [(ci, c, r) for ci, c in enumerate(classes) for r in rows_by_cls[c]]
        n = len(all_rows)
        with np.load(backbone_path) as backbone:
            text_net = VanillaCLIPTextMS(backbone)
            text_net.set_train(False)
            unique_anc = np.empty((len(classes), 768, 2), dtype=np.float32)
            for ci, cls in enumerate(classes):
                cols = [normalized(ops.mean(text_net(ms.Tensor(ids, ms.int32)), axis=0)) for ids in tok_map[cls]]
                unique_anc[ci] = ops.stack(tuple(cols), axis=-1).asnumpy().astype(np.float32)
            del text_net
            gc.collect()

            vis_net = VanillaCLIPVisionDualMS(backbone, vv_start_layer=6)
            vis_net.set_train(False)
            all_qkv4 = np.empty((n, 4, 1369, 1024), dtype=np.float16)
            all_vv24 = np.empty((n, 1369, 768), dtype=np.float16)
            all_cls = np.empty((n, 768), dtype=np.float32)
            all_cids = np.empty((n,), dtype=np.int32)
            all_lbl = np.empty((n,), dtype=np.int32)
            all_mk = np.zeros((n, 1, TRAIN_SIDE, TRAIN_SIDE), dtype=np.uint8)
            for s in range(0, n, extract_bs):
                e = min(s + extract_bs, n)
                imgs = []
                for k, (ci, _, row) in enumerate(all_rows[s:e]):
                    idx = s + k
                    with Image.open(row["img_path"]) as im:
                        imgs.append(preprocess_np(im))
                    lb = int(row["anomaly"])
                    all_cids[idx], all_lbl[idx] = ci, lb
                    if lb and row["mask_path"] is not None:
                        all_mk[idx, 0] = load_mask_bin(row["mask_path"], lb, size=TRAIN_SIDE, interp=Image.Resampling.NEAREST).astype(np.uint8)
                q4, v24, c7 = vis_net(ms.Tensor(np.stack(imgs, axis=0), dtype=ms.float32))
                all_qkv4[s:e] = q4.asnumpy().astype(np.float16)
                all_vv24[s:e] = v24.asnumpy().astype(np.float16)
                all_cls[s:e] = c7.asnumpy().astype(np.float32)
                if e == n or ((s // extract_bs) + 1) % 25 == 0:
                    print(f"  extracted {e:4d}/{n} ({time.perf_counter() - t0:.1f}s)", flush=True)
            del vis_net
            gc.collect()
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(cache_dir / "qkv4.npy", all_qkv4)
            np.save(cache_dir / "vv24.npy", all_vv24)
            np.save(cache_dir / "cls.npy", all_cls)
            np.save(cache_dir / "unique_anc.npy", unique_anc)
            np.save(cache_dir / "cids.npy", all_cids)
            np.save(cache_dir / "lbl.npy", all_lbl)
            np.save(cache_dir / "mk.npy", all_mk)
            (cache_dir / "meta.json").write_text(json.dumps({"classes": classes, "n": n}) + "\n", encoding="utf-8")

    n = len(all_lbl)
    mdl = AsymCLIPMS(use_train_gate=train_gate, seed=seed, bounded=bounded)
    mdl.set_train(True)
    ps = ms.ParameterTuple(mdl.trainable_params())
    opt = ExactAdamW(ps, weight_decay=weight_decay)

    def objective(q4, v24, c7, ab, mk, lb):
        lgs, _, det_f, _ = mdl(q4, v24, c7, ab)
        ups = tuple(ops.interpolate(lg, size=(TRAIN_SIDE, TRAIN_SIDE), mode="bilinear", align_corners=True) for lg in lgs)
        log_w = _log_softmax(mdl.base_alpha, axis=-1)
        log_p_f = _logsumexp(ops.stack(tuple(log_w[k] + _log_softmax(ups[k], axis=1) for k in range(5)), axis=0), axis=0)
        fused_seg = stable_logprob_2class_seg_loss_ms(log_p_f, mk)
        aux_seg = sum(stable_logprob_2class_seg_loss_ms(_log_softmax(u, axis=1), mk) for u in ups) / 5.0
        dl = ops.matmul(det_f[:, None, :], ab)[:, 0, :] * 100.0
        det_loss = ops.cross_entropy(ops.stack((dl[:, 0], dl[:, 1] + mdl.det_bias), axis=-1), lb)
        return 2.0 * fused_seg + 2.0 * aux_seg + 0.5 * det_loss

    grad_fn = ms.value_and_grad(objective, None, ps)
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        lr_ep = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * ep / float(epochs))))
        order = rng.permutation(n)
        ep_losses = []
        t_ep = time.perf_counter()
        for s in range(0, n, batch_size):
            idx = order[s : s + batch_size]
            lv, grads = grad_fn(
                ms.Tensor(all_qkv4[idx]).astype(ms.float32),
                ms.Tensor(all_vv24[idx]).astype(ms.float32),
                ms.Tensor(all_cls[idx], ms.float32),
                ms.Tensor(unique_anc[all_cids[idx]], ms.float32),
                ms.Tensor(all_mk[idx]).astype(ms.float32),
                ms.Tensor(all_lbl[idx], ms.int32),
            )
            loss = float(lv.asnumpy().item())
            if not math.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in epoch {ep + 1}, batch offset {s}")
            opt.step(ops.clip_by_global_norm(grads, clip_norm=2.0), lr_ep)
            ep_losses.append(loss)
        # Export stripped 12-key FP32 deployment weights (train-only gate discarded)
        state = mdl.state_dict_np()
        if not all(np.isfinite(value).all() for value in state.values()):
            raise FloatingPointError("Nonfinite deployment weights")
        atomic_npz(ckpt_out, state)
        if train_gate:
            print(f"  max abs training gate parameter (layer 6): {np.abs(mdl.lc_b0.asnumpy()).max():.8f}", flush=True)
        print(f"  [Ascend v2 ep {ep + 1:2d}/{epochs}] lr={lr_ep:.5f} loss={np.mean(ep_losses):.4f} ({time.perf_counter() - t_ep:.1f}s)", flush=True)


def step_eval(dataset: str, backbone_path: Path, ckpt_path: Path, data_root: Path, out_dir: Path, batch_size: int = 8) -> None:
    rows_by_cls, tok_map = load_eval_dataset(dataset, data_root)
    config_path = ckpt_path.with_suffix(".config.json")
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {"bounded": True}
    mdl = AsymCLIPMS(use_train_gate=False, seed=111, bounded=config["bounded"])
    with np.load(ckpt_path, allow_pickle=False) as ck:
        mdl.load_state_np({k: ck[k] for k in ck.files})
    mdl.set_train(False)

    ds_dir = out_dir / f"eval_{dataset.lower()}"
    ds_dir.mkdir(parents=True, exist_ok=True)
    modes = ("raw_s07", "sr_red_only", "db_s07")
    per_mode = {m: [] for m in modes}
    t0 = time.perf_counter()

    with np.load(backbone_path, allow_pickle=False) as backbone:
        text_net = VanillaCLIPTextMS(backbone)
        text_net.set_train(False)
        vocab = {}
        for cls in sorted(rows_by_cls):
            cols = [normalized(ops.mean(text_net(ms.Tensor(ids, ms.int32)), axis=0)) for ids in tok_map[cls]]
            vocab[cls] = ops.stack(tuple(cols), axis=-1)
        del text_net
        gc.collect()

        vis_net = VanillaCLIPVisionDualMS(backbone, vv_start_layer=6)
        vis_net.set_train(False)
        for cls in sorted(rows_by_cls):
            rows = rows_by_cls[cls]
            n = len(rows)
            lbls = np.array([int(r["anomaly"]) for r in rows], dtype=np.int32)
            m_bi = np.empty((n, SIDE, SIDE), dtype=bool)
            maps = {m: np.empty((n, SIDE, SIDE), dtype=np.float32) for m in modes}
            dets = np.empty(n, dtype=np.float32)
            anc_base = vocab[cls]
            for s in range(0, n, batch_size):
                e = min(s + batch_size, n)
                b = e - s
                imgs = []
                for k, r in enumerate(rows[s:e]):
                    with Image.open(r["img_path"]) as im:
                        imgs.append(preprocess_np(im))
                    m_bi[s + k] = load_mask_bin(r["mask_path"], r["anomaly"], size=SIDE, interp=Image.Resampling.BILINEAR)
                qkv4_b, vv24_b, cls_b = vis_net(ms.Tensor(np.stack(imgs, axis=0), dtype=ms.float32))
                anc_b = ops.broadcast_to(anc_base[None, :, :], (b, 768, 2))
                lgs, _, det_f, w = mdl(qkv4_b, vv24_b, cls_b, anc_b)
                sc_d = ops.matmul(det_f[:, None, :], anc_b)[:, 0, :]
                dets[s:e] = (0.5 * (sc_d[:, 1] - sc_d[:, 0] + 1.0)).asnumpy()
                raw_m, q50_m, db_m = compute_asymclip_maps_ms(lgs, qkv4_b, vv24_b, w, sigma=0.7)
                maps["raw_s07"][s:e] = raw_m.asnumpy()
                maps["sr_red_only"][s:e] = q50_m.asnumpy()
                maps["db_s07"][s:e] = db_m.asnumpy()

            pre_bi = prepare_region_weights(m_bi)
            for m in modes:
                nm_map, fi, hmax, d_norm = combine_class_scores_np(maps[m], dets)
                cm_bi = class_metrics(m_bi, nm_map, precomputed=pre_bi)
                im_m = image_metrics(lbls, fi)
                ifpr = image_fpr_at_tpr(lbls, fi)
                pfpr = pixel_fpr_at_tpr(m_bi, nm_map, lbls)
                fp = normal_fp_stats(lbls, nm_map, fi)
                fz, nz = compute_z_sep(nm_map, m_bi, lbls)
                rec = {
                    "class": cls,
                    "type": ("TEX" if cls in MVTEC_TEX_CLASSES else "OBJ") if dataset.lower() == "mvtec" else "IND",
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
                per_mode[m].append(rec)
            r0 = per_mode["raw_s07"][-1]
            print(
                f"  [Ascend v2 {dataset}] {cls:16s} raw AP={r0['common_pixel_ap']*100:.2f}% "
                f"PRO={r0['common_pixel_aupro_030']*100:.2f}% iAUC={r0['image_auroc']*100:.2f}%",
                flush=True,
            )

    summary = {"dataset": dataset, "mindspore": ms.__version__, "elapsed_s": round(time.perf_counter() - t0, 2), "modes": {}}
    summary["model_config"] = config
    for m in modes:
        rows = per_mode[m]
        summary["modes"][m] = {k: float(np.mean([r[k] for r in rows])) for k in SUMMARY_FIELDS}
        with (ds_dir / f"per_class_{m}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    (ds_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Native MindSpore / Ascend 910B4 AsymCLIP v2 Runner")
    p.add_argument("--step", choices=("train", "eval", "all"), default="all")
    p.add_argument("--backbone", type=Path, required=True, help="518px backbone.npz")
    p.add_argument("--checkpoint", type=Path, required=True, help="AsymCLIP v2 12-key .npz checkpoint path")
    p.add_argument("--visa-root", type=Path, default=Path("data/visa"))
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--datasets", nargs="+", default=["mvtec", "mpdd", "btad"])
    p.add_argument("--output", type=Path, default=Path("runs/asymclip-v2-ascend"))
    p.add_argument("--device", choices=("Ascend", "CPU"), default="Ascend")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=111)
    p.add_argument("--residual-mode", choices=("bounded", "unbounded"), default="bounded", help="Training only. Evaluation reads the checkpoint configuration.")
    p.add_argument("--no-train-gate", action="store_true", help="Disable local contrast gating during training.")
    args = p.parse_args()

    configure_device(args.device, args.seed)
    if args.step in ("train", "all"):
        step_train(args.backbone, args.visa_root, args.checkpoint, cache_dir=args.cache_dir, epochs=args.epochs,
                   batch_size=args.batch_size, seed=args.seed, bounded=args.residual_mode == "bounded",
                   train_gate=not args.no_train_gate)
    if args.step in ("eval", "all"):
        for ds in args.datasets:
            step_eval(ds, args.backbone, args.checkpoint, args.data_root, args.output, batch_size=args.eval_batch_size)


if __name__ == "__main__":
    main()
