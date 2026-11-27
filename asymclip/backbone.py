"""100% Frozen Unmodified OpenAI CLIP ViT-L/14@518 Dual-Path Backbone (PyTorch).

Zero internal encoder adapters are inserted into CLIP.
From a single forward pass, the vision encoder extracts:
  - `qkv_1024_taps`: 4 x [B, 1369, 1024] L2-normalized pre-projection QKV patch features (L6, L12, L18, L24)
  - `vv_l24_768`:    [B, 1369, 768]      L2-normalized DPAM no-MLP V-V patch features at L24 (already in joint space)
  - `cls_768`:       [B, 768]            L2-normalized global CLS embedding (already in joint space)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_tensor(state: Mapping[str, np.ndarray], key: str, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(state[key], dtype=np.float32), device=device)


def _l2_norm(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1, eps=1e-12)


def load_clip_backbone_arrays(path: str | Path, side: int = 518) -> dict[str, np.ndarray]:
    """Load a converted 518px `backbone.npz` OR directly convert OpenAI `ViT-L-14-336px.pt` in memory."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return {k: np.asarray(z[k], dtype=np.float32) for k in z.files}

    # Direct load from official OpenAI TorchScript `ViT-L-14-336px.pt`
    with path.open("rb") as f:
        state = torch.jit.load(f, map_location="cpu").state_dict()
    for unused in ("vocab_size", "context_length", "input_resolution"):
        state.pop(unused, None)
    pos = state["visual.positional_embedding"].float()
    if tuple(pos.shape) != (577, 1024):
        raise ValueError(f"Expected OpenAI ViT-L/14@336 positional_embedding (577, 1024), got {tuple(pos.shape)}")
    grid = side // 14
    if grid != 24:
        pixels = pos[1:].reshape(1, 24, 24, -1).permute(0, 3, 1, 2)
        pixels = F.interpolate(pixels, size=(grid, grid), mode="bicubic", antialias=True, align_corners=False)
        state["visual.positional_embedding"] = torch.cat([pos[:1], pixels.permute(0, 2, 3, 1).reshape(grid * grid, -1)], dim=0)
    return {k: v.detach().float().numpy() for k, v in state.items()}


class VanillaCLIPBlock(nn.Module):
    """Unmodified CLIP Transformer block supporting ordinary QKV and CLIP-Surgery no-MLP DPAM V-V forward."""

    def __init__(self, state: Mapping[str, np.ndarray], prefix: str, width: int, device: torch.device):
        super().__init__()
        self.width = int(width)
        self.heads = self.width // 64
        self.ln1_w = _to_tensor(state, prefix + ".ln_1.weight", device)
        self.ln1_b = _to_tensor(state, prefix + ".ln_1.bias", device)
        self.ln2_w = _to_tensor(state, prefix + ".ln_2.weight", device)
        self.ln2_b = _to_tensor(state, prefix + ".ln_2.bias", device)
        self.qkv_w = _to_tensor(state, prefix + ".attn.in_proj_weight", device)
        self.qkv_b = _to_tensor(state, prefix + ".attn.in_proj_bias", device)
        self.out_w = _to_tensor(state, prefix + ".attn.out_proj.weight", device)
        self.out_b = _to_tensor(state, prefix + ".attn.out_proj.bias", device)
        self.fc_w = _to_tensor(state, prefix + ".mlp.c_fc.weight", device)
        self.fc_b = _to_tensor(state, prefix + ".mlp.c_fc.bias", device)
        self.proj_w = _to_tensor(state, prefix + ".mlp.c_proj.weight", device)
        self.proj_b = _to_tensor(state, prefix + ".mlp.c_proj.bias", device)

    def forward_qkv(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, n, d = x.shape
        n1 = F.layer_norm(x, (d,), self.ln1_w, self.ln1_b, eps=1e-5)
        packed = (n1 @ self.qkv_w.t() + self.qkv_b).reshape(b, n, 3, self.heads, 64).permute(2, 0, 3, 1, 4)
        q, k, v = packed[0], packed[1], packed[2]
        scores = (q * 0.125) @ k.transpose(-1, -2)
        if mask is not None:
            scores = scores + mask
        ctx = torch.softmax(scores, dim=-1) @ v
        x = x + (ctx.permute(0, 2, 1, 3).reshape(b, n, d) @ self.out_w.t() + self.out_b)
        n2 = F.layer_norm(x, (d,), self.ln2_w, self.ln2_b, eps=1e-5)
        z = n2 @ self.fc_w.t() + self.fc_b
        z = 0.5 * z * (1.0 + torch.erf(z / math.sqrt(2.0)))
        return x + (z @ self.proj_w.t() + self.proj_b)

    def forward_dpam(self, ord_x: torch.Tensor, mod_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Dual-path block: ordinary QKV+MLP for global CLS & QKV taps; V-V without MLP for local DPAM."""
        b, n, d = ord_x.shape
        n1 = F.layer_norm(ord_x, (d,), self.ln1_w, self.ln1_b, eps=1e-5)
        packed = (n1 @ self.qkv_w.t() + self.qkv_b).reshape(b, n, 3, self.heads, 64).permute(2, 0, 3, 1, 4)
        q, k, v = packed[0], packed[1], packed[2]

        # Ordinary QKV path (with MLP)
        ctx_qkv = (torch.softmax((q * 0.125) @ k.transpose(-1, -2), dim=-1) @ v).permute(0, 2, 1, 3).reshape(b, n, d)
        ord_x = ord_x + (ctx_qkv @ self.out_w.t() + self.out_b)
        n2 = F.layer_norm(ord_x, (d,), self.ln2_w, self.ln2_b, eps=1e-5)
        z = n2 @ self.fc_w.t() + self.fc_b
        z = 0.5 * z * (1.0 + torch.erf(z / math.sqrt(2.0)))
        ord_x = ord_x + (z @ self.proj_w.t() + self.proj_b)

        # Intra-image V-V DPAM path (no MLP -> preserves spatial polarity in CLIP joint space)
        ctx_vv = (torch.softmax((v * 0.125) @ v.transpose(-1, -2), dim=-1) @ v).permute(0, 2, 1, 3).reshape(b, n, d)
        mod_x = mod_x + (ctx_vv @ self.out_w.t() + self.out_b)
        return ord_x, mod_x


class VanillaCLIPVisionDual:
    """Frozen unmodified CLIP ViT-L/14@518 dual-path vision encoder."""

    def __init__(self, backbone: Mapping[str, np.ndarray], device: torch.device, vv_start_layer: int = 6):
        self.device = device
        self.vv_start_layer = int(vv_start_layer)
        self.patch = _to_tensor(backbone, "visual.conv1.weight", device)
        self.cls = _to_tensor(backbone, "visual.class_embedding", device)
        self.pos = _to_tensor(backbone, "visual.positional_embedding", device)
        self.pre_w = _to_tensor(backbone, "visual.ln_pre.weight", device)
        self.pre_b = _to_tensor(backbone, "visual.ln_pre.bias", device)
        self.post_w = _to_tensor(backbone, "visual.ln_post.weight", device)
        self.post_b = _to_tensor(backbone, "visual.ln_post.bias", device)
        self.proj = _to_tensor(backbone, "visual.proj", device)  # [1024, 768]
        self.blocks = [VanillaCLIPBlock(backbone, f"visual.transformer.resblocks.{i}", 1024, device) for i in range(24)]

    @torch.no_grad()
    def __call__(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(qkv4 [B,4,1369,1024], vv_l24 [B,1369,768], cls_768 [B,768])`."""
        b, _, h, w = image.shape
        d = self.patch.shape[0]
        tiles = image.reshape(b, 3, h // 14, 14, w // 14, 14).permute(0, 2, 4, 1, 3, 5)
        x = tiles.reshape(b, (h // 14) * (w // 14), -1) @ self.patch.reshape(d, -1).t()
        cls = self.cls.reshape(1, 1, d).expand(b, 1, d)
        ordinary = F.layer_norm(torch.cat((cls, x), dim=1) + self.pos, (d,), self.pre_w, self.pre_b, eps=1e-5)
        modified = ordinary
        qkv_taps = []
        vv_l24_768 = None
        for idx, blk in enumerate(self.blocks, start=1):
            if idx < self.vv_start_layer:
                ordinary = blk.forward_qkv(ordinary)
                modified = ordinary
            else:
                ordinary, modified = blk.forward_dpam(ordinary, modified)
            if idx in (6, 12, 18, 24):
                qkv_taps.append(_l2_norm(ordinary[:, 1:, :]))
            if idx == 24:
                p_post = F.layer_norm(modified[:, 1:, :], (d,), self.post_w, self.post_b, eps=1e-5)
                vv_l24_768 = _l2_norm(p_post @ self.proj)
        cls_post = F.layer_norm(ordinary[:, 0, :], (d,), self.post_w, self.post_b, eps=1e-5)
        cls_768 = _l2_norm(cls_post @ self.proj)
        qkv4 = torch.stack(qkv_taps, dim=1)  # [B, 4, 1369, 1024]
        return qkv4, vv_l24_768, cls_768


class VanillaCLIPText:
    """Frozen unmodified CLIP ViT-L/14 text encoder."""

    def __init__(self, backbone: Mapping[str, np.ndarray], device: torch.device):
        self.device = device
        self.embed = _to_tensor(backbone, "token_embedding.weight", device)
        self.pos = _to_tensor(backbone, "positional_embedding", device)
        self.blocks = [VanillaCLIPBlock(backbone, f"transformer.resblocks.{i}", 768, device) for i in range(12)]
        self.final_w = _to_tensor(backbone, "ln_final.weight", device)
        self.final_b = _to_tensor(backbone, "ln_final.bias", device)
        self.text_proj = _to_tensor(backbone, "text_projection", device)  # [768, 768]
        self.mask = torch.triu(torch.full((77, 77), -torch.inf, dtype=torch.float32, device=device), diagonal=1)

    @torch.no_grad()
    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed[tokens] + self.pos
        for blk in self.blocks:
            x = blk.forward_qkv(x, self.mask)
        x = F.layer_norm(x, (768,), self.final_w, self.final_b, eps=1e-5)
        eot = torch.argmax(tokens, dim=1)
        picked = x[torch.arange(tokens.shape[0], device=self.device), eot]
        return _l2_norm(picked @ self.text_proj)

    @torch.no_grad()
    def encode_class_anchor(self, norm_tokens: np.ndarray, anom_tokens: np.ndarray) -> torch.Tensor:
        """Encode `(normal_templates, abnormal_templates)` into a `[768, 2]` unit-normalized anchor pair."""
        tn = torch.as_tensor(norm_tokens, dtype=torch.long, device=self.device)
        ta = torch.as_tensor(anom_tokens, dtype=torch.long, device=self.device)
        c_n = _l2_norm(self(tn).mean(dim=0))
        c_a = _l2_norm(self(ta).mean(dim=0))
        return torch.stack((c_n, c_a), dim=-1)
