"""Standalone PyTorch Evaluator for AnomalyCLIP (ICLR 2024) under the Unified 518x518 Protocol.

Consumes official OpenAI CLIP (`ViT-L-14-336px.pt`) + official AnomalyCLIP prompt checkpoint
(`9_12_4_multiscale/epoch_15.pth`), or a pre-converted `.npz` bundle. NO third-party weights are bundled.
Official AnomalyCLIP repository: https://github.com/zqhang/AnomalyCLIP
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

from asymclip.data import MVTEC_TEX_CLASSES, SIDE, load_eval_dataset, load_mask_bin, preprocess_np
from asymclip.metrics import PIXEL_FIELDS, class_metrics, image_fpr_at_tpr, image_metrics, prepare_region_weights

GRID = SIDE // 14
VISION_WIDTH = 1024
VISION_LAYERS = 24
DPAM_LAYER = 20
TEXT_WIDTH = 768
TEXT_LAYERS = 12
TEXT_LENGTH = 77
PROMPT_DEPTH = 9
CONTEXT_LENGTH = 12
DEEP_LENGTH = 4
TEMPERATURE = 0.07
SIGMA = 4.0


def _norm(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1, eps=1e-12)


def _load_anomalyclip_state(clip_path: Path | None, adapter_path: Path | None, npz_path: Path | None) -> dict[str, np.ndarray]:
    if npz_path is not None:
        with np.load(npz_path, allow_pickle=False) as z:
            return {k: np.asarray(z[k], dtype=np.float32) for k in z.files}
    with clip_path.open("rb") as f:
        backbone = torch.jit.load(f, map_location="cpu").state_dict()
    p = backbone["visual.positional_embedding"].float()
    patches = F.interpolate(p[1:].t().reshape(1, VISION_WIDTH, 24, 24), size=(GRID, GRID), mode="bilinear", align_corners=False)
    backbone["visual.positional_embedding"] = torch.cat((p[:1], patches.flatten(2)[0].t()), dim=0)
    unused = {"input_resolution", "context_length", "vocab_size", "logit_scale", "token_embedding.weight"}
    weights = {k: v.detach().float().numpy() for k, v in backbone.items() if k not in unused}

    pl = torch.load(adapter_path, map_location="cpu", weights_only=True)["prompt_learner"]
    for name, stem in (("prefix", "token_prefix"), ("context", "ctx"), ("suffix", "token_suffix")):
        weights[f"prompt.{name}"] = torch.cat([pl[f"{stem}_pos"], pl[f"{stem}_neg"]], dim=0).squeeze(1).float().numpy()
    toks = torch.cat([pl["tokenized_prompts_pos"], pl["tokenized_prompts_neg"]]).reshape(2, TEXT_LENGTH)
    weights["prompt.eot"] = toks.argmax(dim=-1).int().numpy()
    deep = torch.stack([pl[f"compound_prompts_text.{i}"] for i in range(PROMPT_DEPTH - 1)])
    weights["prompt.deep"] = deep.half().float().numpy()
    return weights


def _gaussian_matrix(side: int = SIDE, sigma: float = SIGMA, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    radius = int(4 * sigma)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    rows = np.arange(side)
    reflect = np.lib.stride_tricks.sliding_window_view(np.pad(rows, radius, mode="symmetric"), kernel.size)
    mat = np.zeros((side, side), dtype=np.float64)
    np.add.at(mat, (rows[:, None], reflect), kernel)
    return torch.as_tensor(mat.astype(np.float32), device=device)


class QuickGELUBlock:
    def __init__(self, state: dict[str, np.ndarray], prefix: str, width: int, device: torch.device):
        self.heads = width // 64
        self.width = width
        t = lambda k: torch.as_tensor(state[k], dtype=torch.float32, device=device)
        self.ln1_w, self.ln1_b = t(prefix + ".ln_1.weight"), t(prefix + ".ln_1.bias")
        self.ln2_w, self.ln2_b = t(prefix + ".ln_2.weight"), t(prefix + ".ln_2.bias")
        self.qkv_w, self.qkv_b = t(prefix + ".attn.in_proj_weight"), t(prefix + ".attn.in_proj_bias")
        self.out_w, self.out_b = t(prefix + ".attn.out_proj.weight"), t(prefix + ".attn.out_proj.bias")
        self.fc_w, self.fc_b = t(prefix + ".mlp.c_fc.weight"), t(prefix + ".mlp.c_fc.bias")
        self.proj_w, self.proj_b = t(prefix + ".mlp.c_proj.weight"), t(prefix + ".mlp.c_proj.bias")

    def _qkv(self, x: torch.Tensor):
        b, n, d = x.shape
        n1 = F.layer_norm(x, (d,), self.ln1_w, self.ln1_b, eps=1e-5)
        packed = (n1 @ self.qkv_w.t() + self.qkv_b).reshape(b, n, 3, self.heads, 64).permute(2, 0, 3, 1, 4)
        return packed[0], packed[1], packed[2]

    def _attn(self, q, k, v, mask=None):
        b, h, n, d = v.shape
        logits = (q * 0.125) @ k.transpose(-1, -2)
        if mask is not None:
            logits = logits + mask
        ctx = (torch.softmax(logits, dim=-1) @ v).permute(0, 2, 1, 3).reshape(b, n, h * d)
        return ctx @ self.out_w.t() + self.out_b

    def _ffn(self, x: torch.Tensor) -> torch.Tensor:
        z = F.layer_norm(x, (self.width,), self.ln2_w, self.ln2_b, eps=1e-5) @ self.fc_w.t() + self.fc_b
        return x + ((z * torch.sigmoid(1.702 * z)) @ self.proj_w.t() + self.proj_b)

    def forward_orig(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        q, k, v = self._qkv(x)
        return self._ffn(x + self._attn(q, k, v, mask))

    def forward_dpam(self, orig: torch.Tensor, local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q, k, v = self._qkv(orig)
        orig = self._ffn(orig + self._attn(q, k, v))
        local = local + self._attn(v, v, v)
        return orig, local


class AnomalyCLIPModel:
    def __init__(self, state: dict[str, np.ndarray], device: torch.device):
        self.device = device
        t = lambda k: torch.as_tensor(state[k], dtype=torch.float32, device=device)

        # Encode object-agnostic learned prompts once
        t_blocks = [QuickGELUBlock(state, f"transformer.resblocks.{i}", TEXT_WIDTH, device) for i in range(TEXT_LAYERS)]
        t_mask = torch.triu(torch.full((TEXT_LENGTH, TEXT_LENGTH), -torch.inf, dtype=torch.float32, device=device), diagonal=1)
        tx = torch.cat((t("prompt.prefix"), t("prompt.context"), t("prompt.suffix")), dim=1) + t("positional_embedding")
        deep = t("prompt.deep")
        for i, blk in enumerate(t_blocks):
            if 0 < i < PROMPT_DEPTH:
                dp = deep[i - 1 : i].expand(2, DEEP_LENGTH, TEXT_WIDTH)
                tx = torch.cat((tx[:, :1], dp, tx[:, 1 + DEEP_LENGTH :]), dim=1)
            tx = blk.forward_orig(tx, t_mask)
        tx = F.layer_norm(tx, (TEXT_WIDTH,), t("ln_final.weight"), t("ln_final.bias"), eps=1e-5)
        eot = torch.as_tensor(state["prompt.eot"], dtype=torch.long, device=device)
        self.text = _norm(tx[torch.arange(2, device=device), eot] @ t("text_projection"))  # [2, 768]

        self.patch = t("visual.conv1.weight")
        self.cls = t("visual.class_embedding")
        self.pos = t("visual.positional_embedding")
        self.pre_w, self.pre_b = t("visual.ln_pre.weight"), t("visual.ln_pre.bias")
        self.post_w, self.post_b = t("visual.ln_post.weight"), t("visual.ln_post.bias")
        self.vis_proj = t("visual.proj")
        self.first_dpam = VISION_LAYERS - (DPAM_LAYER - 1)
        self.v_blocks = [QuickGELUBlock(state, f"visual.transformer.resblocks.{i}", VISION_WIDTH, device) for i in range(VISION_LAYERS)]
        self.gauss = _gaussian_matrix(SIDE, SIGMA, device)

    @torch.no_grad()
    def __call__(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = image.shape[0]
        pixels = image.reshape(b, 3, GRID, 14, GRID, 14).permute(0, 2, 4, 1, 3, 5).reshape(b, GRID * GRID, -1)
        patches = pixels @ self.patch.reshape(VISION_WIDTH, -1).t()
        cls = self.cls.reshape(1, 1, -1).expand(b, 1, VISION_WIDTH)
        orig = F.layer_norm(torch.cat((cls, patches), dim=1) + self.pos, (VISION_WIDTH,), self.pre_w, self.pre_b, eps=1e-5)
        for blk in self.v_blocks[: self.first_dpam]:
            orig = blk.forward_orig(orig)
        local = orig
        for blk in self.v_blocks[self.first_dpam :]:
            orig, local = blk.forward_dpam(orig, local)
        # Official AnomalyCLIP CLS skips ln_post
        cls_f = orig[:, 0] @ self.vis_proj
        loc_f = F.layer_norm(local[:, 1:], (VISION_WIDTH,), self.post_w, self.post_b, eps=1e-5) @ self.vis_proj

        img_score = torch.softmax((_norm(cls_f) @ self.text.t()) / TEMPERATURE, dim=-1)[:, 1]
        sim = (_norm(loc_f)[:, :, None, :] * self.text[None, None, :, :]).sum(dim=-1)
        probs = torch.softmax(sim / TEMPERATURE, dim=-1).transpose(1, 2).reshape(b, 2, GRID, GRID)
        up = F.interpolate(probs, size=(SIDE, SIDE), mode="bilinear", align_corners=False)
        amap = (up[:, 1] + 1.0 - up[:, 0]) * 0.5
        return self.gauss @ amap @ self.gauss.t(), img_score


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate AnomalyCLIP under the unified 518x518 protocol")
    p.add_argument("--clip", type=Path, default=None, help="Official OpenAI ViT-L-14-336px.pt")
    p.add_argument("--adapter", type=Path, default=None, help="Official AnomalyCLIP 9_12_4_multiscale/epoch_15.pth")
    p.add_argument("--weights-npz", type=Path, default=None, help="Optional pre-converted anomalyclip_weights.npz")
    p.add_argument("--dataset", choices=("mvtec", "mpdd", "btad"), default="mvtec")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("runs/eval-anomalyclip"))
    p.add_argument("--classes", nargs="*", default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if args.weights_npz is None and (args.clip is None or args.adapter is None):
        p.error("Provide either --weights-npz OR both --clip and --adapter")

    device = torch.device(args.device)
    model = AnomalyCLIPModel(_load_anomalyclip_state(args.clip, args.adapter, args.weights_npz), device)
    rows_by_cls, _ = load_eval_dataset(args.dataset, args.data_root, classes=args.classes)

    results = []
    t0 = time.perf_counter()
    for cls in sorted(rows_by_cls):
        rows = rows_by_cls[cls]
        n = len(rows)
        lbls = np.array([int(r["anomaly"]) for r in rows], dtype=np.int32)
        m_bi = np.empty((n, SIDE, SIDE), dtype=bool)
        maps = np.empty((n, SIDE, SIDE), dtype=np.float32)
        scores = np.empty(n, dtype=np.float32)

        for s in range(0, n, args.batch_size):
            e = min(s + args.batch_size, n)
            imgs = []
            for k, r in enumerate(rows[s:e]):
                with Image.open(r["img_path"]) as im:
                    imgs.append(preprocess_np(im))
                m_bi[s + k] = load_mask_bin(r["mask_path"], r["anomaly"], size=SIDE, interp=Image.Resampling.BILINEAR)
            am, sc = model(torch.as_tensor(np.stack(imgs, axis=0), dtype=torch.float32, device=device))
            maps[s:e] = am.cpu().numpy()
            scores[s:e] = sc.cpu().numpy()

        cm = class_metrics(m_bi, maps, precomputed=prepare_region_weights(m_bi))
        im_m = image_metrics(lbls, scores)
        ifpr = image_fpr_at_tpr(lbls, scores)
        rec = {
            "class": cls,
            "type": ("TEX" if cls in MVTEC_TEX_CLASSES else "OBJ") if args.dataset == "mvtec" else "IND",
            **im_m,
            **ifpr,
            **{"common_" + k: cm[k] for k in PIXEL_FIELDS},
        }
        results.append(rec)
        print(f"  [AnomalyCLIP | {args.dataset}] {cls:16s} AP={rec['common_pixel_ap']*100:5.2f} PRO={rec['common_pixel_aupro_030']*100:5.2f} iAUC={rec['image_auroc']*100:5.2f}", flush=True)
        del m_bi, maps
        gc.collect()

    args.output.mkdir(parents=True, exist_ok=True)
    keys = ("common_pixel_ap", "common_pixel_aupro_030", "common_pixel_auroc", "image_auroc", "image_ap", "img_fpr_at_tpr90", "img_fpr_at_tpr95")
    mean = {k: float(np.mean([r[k] for r in results])) for k in keys}
    (args.output / "summary.json").write_text(json.dumps({"method": "AnomalyCLIP", "dataset": args.dataset, "elapsed_s": round(time.perf_counter() - t0, 2), "macro_mean": mean}, indent=2) + "\n", encoding="utf-8")
    with (args.output / "per_class.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"[AnomalyCLIP SUMMARY] AP={mean['common_pixel_ap']*100:.2f}% PRO={mean['common_pixel_aupro_030']*100:.2f}% pAUC={mean['common_pixel_auroc']*100:.2f}% iAUC={mean['image_auroc']*100:.2f}%")


if __name__ == "__main__":
    main()
