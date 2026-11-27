"""Standalone PyTorch Evaluator for VCP-CLIP (ECCV 2024) under the Unified 518x518 Protocol.

Consumes official OpenAI CLIP (`ViT-L-14-336px.pt`) + official VCP-CLIP checkpoint (`train_visa.pth`),
or a pre-converted `.npz` bundle. NO third-party weights are included in this repo.
Official VCP-CLIP repository: https://github.com/xiaozhen228/VCP-CLIP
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

from asymclip.backbone import VanillaCLIPBlock
from asymclip.data import MVTEC_TEX_CLASSES, SIDE, load_eval_dataset, load_mask_bin, preprocess_np
from asymclip.metrics import PIXEL_FIELDS, class_metrics, prepare_region_weights

GRID = SIDE // 14
TAPS = (6, 12, 18, 24)
VISION_WIDTH = 1024
TEXT_WIDTH = 768
TEXT_LENGTH = 77
CONTEXT_TOKENS = 2
PREFIX_IDS = ((49406, 320, 1125, 539, 320, 886), (49406, 320, 1125, 539, 320, 13568))
SUFFIX_IDS = (49407,) + (0,) * (TEXT_LENGTH - len(PREFIX_IDS[0]) - CONTEXT_TOKENS - 1)
VOCAB_ROWS = tuple(sorted(set(PREFIX_IDS[0] + PREFIX_IDS[1] + SUFFIX_IDS)))


def _norm(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1, eps=1e-12)


def _load_vcp_state(clip_path: Path | None, adapter_path: Path | None, npz_path: Path | None) -> dict[str, np.ndarray]:
    if npz_path is not None:
        with np.load(npz_path, allow_pickle=False) as z:
            return {k: np.asarray(z[k], dtype=np.float32) for k in z.files}
    with clip_path.open("rb") as f:
        backbone = torch.jit.load(f, map_location="cpu").state_dict()
    p = backbone["visual.positional_embedding"].float()
    patches = F.interpolate(p[1:].t().reshape(1, VISION_WIDTH, 24, 24), size=(GRID, GRID), mode="bicubic", antialias=True, align_corners=False)
    backbone["visual.positional_embedding"] = torch.cat((p[:1], patches[0].flatten(1).t()), dim=0)
    backbone["token_embedding.weight"] = backbone["token_embedding.weight"][list(VOCAB_ROWS)]

    ckpt = torch.load(adapter_path, map_location="cpu", weights_only=True)
    weights: dict[str, np.ndarray] = {}
    half_weights = {"visual.conv1.weight", "visual.proj", "text_projection"}
    for name, tensor in backbone.items():
        if name in {"input_resolution", "context_length", "vocab_size", "logit_scale"}:
            continue
        if name in half_weights or ".attn." in name or ".mlp." in name:
            tensor = tensor.half()
        weights[name] = tensor.detach().float().numpy()
    for group in ("New_Lan_Embed", "Zero_try", "trainable_linearlayer"):
        for name, tensor in ckpt[group].items():
            if group == "Zero_try" and name.endswith(".weight"):
                tensor = tensor.squeeze(-1)
            weights[f"{group}.{name}"] = tensor.detach().float().numpy()
    for name in ("prompt_embeddings", "deep_prompt_embeddings", "prompt_proj.weight", "prompt_proj.bias", "prompt_norm.weight", "prompt_norm.bias"):
        weights[name] = ckpt[name].detach().float().numpy()
    return weights


def _gaussian_matrix(side: int = SIDE, sigma: float = 8.0, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    radius = int(4 * sigma)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    index = np.arange(side)
    reflected = np.lib.stride_tricks.sliding_window_view(np.pad(index, radius, mode="symmetric"), kernel.size)
    mat = np.zeros((side, side), dtype=np.float64)
    np.add.at(mat, (index[:, None], reflected), kernel)
    return torch.as_tensor(mat.astype(np.float32), device=device)


class VCPCLIPModel:
    def __init__(self, state: dict[str, np.ndarray], device: torch.device):
        self.device = device
        t = lambda k: torch.as_tensor(state[k], dtype=torch.float32, device=device)

        self.patch = t("visual.conv1.weight")
        self.cls = t("visual.class_embedding")
        self.pos = t("visual.positional_embedding")
        self.pre_w, self.pre_b = t("visual.ln_pre.weight"), t("visual.ln_pre.bias")
        self.post_w, self.post_b = t("visual.ln_post.weight"), t("visual.ln_post.bias")
        self.vis_proj = t("visual.proj")
        self.v_blocks = [VanillaCLIPBlock(state, f"visual.transformer.resblocks.{i}", VISION_WIDTH, device) for i in range(TAPS[-1])]

        self.embed = t("token_embedding.weight")
        self.t_pos = t("positional_embedding")
        self.prefix = torch.as_tensor(np.searchsorted(VOCAB_ROWS, PREFIX_IDS), dtype=torch.long, device=device)
        self.suffix = torch.as_tensor(np.searchsorted(VOCAB_ROWS, SUFFIX_IDS), dtype=torch.long, device=device)
        self.shallow = t("prompt_embeddings")
        self.deep = t("deep_prompt_embeddings")
        self.pp_w, self.pp_b = t("prompt_proj.weight"), t("prompt_proj.bias")
        self.pn_w, self.pn_b = t("prompt_norm.weight"), t("prompt_norm.bias")
        self.fn_w, self.fn_b = t("ln_final.weight"), t("ln_final.bias")
        self.txt_proj = t("text_projection")
        self.t_blocks = [VanillaCLIPBlock(state, f"transformer.resblocks.{i}", TEXT_WIDTH, device) for i in range(12)]
        self.t_mask = torch.triu(torch.full((TEXT_LENGTH, TEXT_LENGTH), -torch.inf, dtype=torch.float32, device=device), diagonal=1)

        self.pre_query = t("New_Lan_Embed.prompt_query")
        self.pre_kernel = t("New_Lan_Embed.prompt_linear1.fc.weight")
        self.pre_bias = t("New_Lan_Embed.prompt_linear1.fc.bias")

        self.q_w, self.q_b = t("Zero_try.q_proj_pre.weight"), t("Zero_try.q_proj_pre.bias")
        self.k_w, self.k_b = t("Zero_try.k_proj_pre_1.weight"), t("Zero_try.k_proj_pre_1.bias")
        self.v_w, self.v_b = t("Zero_try.v_proj_pre_1.weight"), t("Zero_try.v_proj_pre_1.bias")
        self.o_w, self.o_b = t("Zero_try.proj_post_t.weight"), t("Zero_try.proj_post_t.bias")

        self.lin_w = [t(f"trainable_linearlayer.fc.{i}.weight") for i in range(len(TAPS))]
        self.lin_b = [t(f"trainable_linearlayer.fc.{i}.bias") for i in range(len(TAPS))]
        self.raw_temp = t("New_Lan_Embed.prompt_temp")
        self.post_temp = t("Zero_try.prompt_temp_l1")
        self.gauss = _gaussian_matrix(SIDE, 8.0, device)

    @torch.no_grad()
    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        b = image.shape[0]
        pixels = image.reshape(b, 3, GRID, 14, GRID, 14).permute(0, 2, 4, 1, 3, 5).reshape(b, GRID * GRID, -1)
        x = pixels @ self.patch.reshape(VISION_WIDTH, -1).t()
        cls = self.cls.reshape(1, 1, -1).expand(b, 1, VISION_WIDTH)
        x = F.layer_norm(torch.cat((cls, x), dim=1) + self.pos, (VISION_WIDTH,), self.pre_w, self.pre_b, eps=1e-5)
        layers = []
        for i, blk in enumerate(self.v_blocks, 1):
            x = blk.forward_qkv(x)
            if i in TAPS:
                layers.append(x[:, 1:])
        glob = F.layer_norm(x[:, 0], (VISION_WIDTH,), self.post_w, self.post_b, eps=1e-5) @ self.vis_proj

        # PreVCP
        zero = torch.zeros_like(glob[:, :1])
        win = torch.stack((torch.cat((zero, glob[:, :-1]), dim=1), glob, torch.cat((glob[:, 1:], zero), dim=1)), dim=-1)
        context = (win[:, None] * self.pre_kernel[None]).sum(dim=-1) + self.pre_bias.reshape(1, CONTEXT_TOKENS, 1)
        ctx = self.pre_query + context

        # Text encoder with shallow + deep prompts
        pref = self.embed[self.prefix][None].expand(b, 2, len(PREFIX_IDS[0]), TEXT_WIDTH)
        suff = self.embed[self.suffix][None, None].expand(b, 2, len(SUFFIX_IDS), TEXT_WIDTH)
        tx = torch.cat((pref, ctx[:, None].expand(b, 2, CONTEXT_TOKENS, TEXT_WIDTH), suff), dim=2).reshape(b * 2, TEXT_LENGTH, TEXT_WIDTH) + self.t_pos
        shallow = (self.shallow @ self.pp_w.t() + self.pp_b).expand(b * 2, 1, TEXT_WIDTH)
        tx = torch.cat((tx[:, :1], shallow, tx[:, 1:-1]), dim=1)
        for i, blk in enumerate(self.t_blocks):
            if i:
                deep = (self.deep[i - 1 : i] @ self.pp_w.t() + self.pp_b).expand(b * 2, 1, TEXT_WIDTH)
                tx = torch.cat((tx[:, :1], deep, tx[:, 2:]), dim=1)
            tx = blk.forward_qkv(tx, self.t_mask)
        eot = tx[:, len(PREFIX_IDS[0]) + CONTEXT_TOKENS + 1]
        eot = F.layer_norm(eot, (TEXT_WIDTH,), self.pn_w, self.pn_b, eps=1e-6)
        eot = F.layer_norm(eot, (TEXT_WIDTH,), self.fn_w, self.fn_b, eps=1e-5)
        text = _norm(eot @ self.txt_proj).reshape(b, 2, TEXT_WIDTH)

        raw_scale, post_scale = torch.exp(self.raw_temp), torch.exp(self.post_temp)
        raws, posts = [], []
        for i, layer in enumerate(layers):
            dense = _norm(layer)
            proj = _norm(layer @ self.lin_w[i].t() + self.lin_b[i])
            # PostVCP 8-head cross-attention
            q = (text @ self.q_w.t() + self.q_b).reshape(b, 2, 8, 128).permute(0, 2, 1, 3)
            k = (dense @ self.k_w.t() + self.k_b).reshape(b, dense.shape[1], 8, 128).permute(0, 2, 3, 1)
            v = (dense @ self.v_w.t() + self.v_b).reshape(b, dense.shape[1], 8, 128).permute(0, 2, 1, 3)
            tuned = (torch.softmax(q @ k, dim=-1) @ v).permute(0, 2, 1, 3).reshape(b, 2, VISION_WIDTH)
            tuned = _norm(tuned @ self.o_w.t() + self.o_b)

            for lg, bucket in ((raw_scale * proj @ text.transpose(-1, -2), raws), (post_scale * dense @ tuned.transpose(-1, -2), posts)):
                g2 = lg.transpose(1, 2).reshape(b, 2, GRID, GRID)
                up = F.interpolate(g2, size=(SIDE, SIDE), mode="bilinear", align_corners=True)
                bucket.append(torch.softmax(up, dim=1)[:, 1])

        fused = 0.2 * torch.stack(raws).mean(dim=0) + 0.8 * torch.stack(posts).mean(dim=0)
        return self.gauss @ fused @ self.gauss.t()


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate VCP-CLIP under the unified 518x518 pixel-localization protocol")
    p.add_argument("--clip", type=Path, default=None, help="Official OpenAI ViT-L-14-336px.pt")
    p.add_argument("--adapter", type=Path, default=None, help="Official VCP-CLIP train_visa.pth")
    p.add_argument("--weights-npz", type=Path, default=None, help="Optional pre-converted vcp_weights.npz")
    p.add_argument("--dataset", choices=("mvtec", "mpdd", "btad"), default="mvtec")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("runs/eval-vcp"))
    p.add_argument("--classes", nargs="*", default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if args.weights_npz is None and (args.clip is None or args.adapter is None):
        p.error("Provide either --weights-npz OR both --clip and --adapter")

    device = torch.device(args.device)
    model = VCPCLIPModel(_load_vcp_state(args.clip, args.adapter, args.weights_npz), device)
    rows_by_cls, _ = load_eval_dataset(args.dataset, args.data_root, classes=args.classes)

    results = []
    t0 = time.perf_counter()
    for cls in sorted(rows_by_cls):
        rows = rows_by_cls[cls]
        n = len(rows)
        m_bi = np.empty((n, SIDE, SIDE), dtype=bool)
        maps = np.empty((n, SIDE, SIDE), dtype=np.float32)
        for s in range(0, n, args.batch_size):
            e = min(s + args.batch_size, n)
            imgs = []
            for k, r in enumerate(rows[s:e]):
                with Image.open(r["img_path"]) as im:
                    imgs.append(preprocess_np(im))
                m_bi[s + k] = load_mask_bin(r["mask_path"], r["anomaly"], size=SIDE, interp=Image.Resampling.BILINEAR, source_threshold=128)
            maps[s:e] = model(torch.as_tensor(np.stack(imgs, axis=0), dtype=torch.float32, device=device)).cpu().numpy()

        cm = class_metrics(m_bi, maps, precomputed=prepare_region_weights(m_bi))
        rec = {"class": cls, "type": ("TEX" if cls in MVTEC_TEX_CLASSES else "OBJ") if args.dataset == "mvtec" else "IND", **{"common_" + k: cm[k] for k in PIXEL_FIELDS}}
        results.append(rec)
        print(f"  [VCP-CLIP | {args.dataset}] {cls:16s} AP={rec['common_pixel_ap']*100:5.2f} PRO={rec['common_pixel_aupro_030']*100:5.2f} pAUC={rec['common_pixel_auroc']*100:5.2f}", flush=True)
        del m_bi, maps
        gc.collect()

    args.output.mkdir(parents=True, exist_ok=True)
    keys = ("common_pixel_ap", "common_pixel_aupro_030", "common_pixel_auroc", "common_pixel_aupro_vcp200")
    mean = {k: float(np.mean([r[k] for r in results if r[k] is not None])) for k in keys}
    (args.output / "summary.json").write_text(json.dumps({"method": "VCP-CLIP", "dataset": args.dataset, "elapsed_s": round(time.perf_counter() - t0, 2), "macro_mean": mean}, indent=2) + "\n", encoding="utf-8")
    with (args.output / "per_class.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"[VCP-CLIP SUMMARY] AP={mean['common_pixel_ap']*100:.2f}% PRO={mean['common_pixel_aupro_030']*100:.2f}% pAUC={mean['common_pixel_auroc']*100:.2f}%")


if __name__ == "__main__":
    main()
