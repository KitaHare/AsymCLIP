"""AsymCLIP Core Architecture & R1–R5 Mechanistic Ablation Variants (PyTorch).

Core thesis: Space-Aware Asymmetric Adaptation on 100% frozen vanilla CLIP ViT-L/14@518.
  1. Unaligned Pre-Projection Local Path (`QKV-1024`, L6/L12/L18/L24):
       - 4 x bias-free pure Linear(1024 -> 768) projections (3,145,728 params)
       - Zero nonlinear spatial convolutions, zero redundant static text rotation
  2. Already-Aligned Semantic Path (`DPAM-L24` + Global `CLS`):
       - Spherical trust-region bounded bottlenecks (`tau_dpam=0.35`, `tau_det=0.30`; 393,217 params)
       - Normal-pixel cosine fidelity constraint (`w_vfid_24=0.30`) on DPAM-L24
       - 2-head exact isometric `SO(768)` Woodbury-Cayley rotation ONLY on the 2 bounded streams (49,184 params)
  3. Calibrated 5-Stream Logit Fusion (15 params):
       - Per-stream learnable `exp(log_scale)`, `logit_bias`, and `softmax(base_alpha)`

Total trainable parameters of locked `AsymCLIP` (`R5_asym_bounded_so2`): 3,588,144 (3.59M, 14.36 MB).
Supports seamless cross-framework `.pt` <-> `.npz` checkpoint loading with MindSpore / Ascend 910B4.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .selfref import SELFREF_DUAL_B, apply_bidirectional_selfref, compute_peer_sim, smooth_to_518

# Strict 5-rung no-SRR mechanistic ladder (R5_asym_bounded_so2 == locked AsymCLIP)
VERDICT_CONFIGS: dict[str, dict] = {
    "R1_qkv4_only": dict(
        qkv_layers=(0, 1, 2, 3),
        use_dpam_l24=False,
        adapt_dpam=False,
        adapt_det=False,
        bounded=False,
        tau_dpam=0.0,
        tau_det=0.0,
        w_vfid_24=0.0,
        use_so_aligned=False,
        dropout=0.20,
    ),
    "R2_sdp_plus": dict(
        qkv_layers=(0, 1, 2, 3),
        use_dpam_l24=True,
        adapt_dpam=False,
        adapt_det=False,
        bounded=False,
        tau_dpam=0.0,
        tau_det=0.0,
        w_vfid_24=0.0,
        use_so_aligned=False,
        dropout=0.20,
    ),
    "R3_unbounded_dual": dict(
        qkv_layers=(0, 1, 2, 3),
        use_dpam_l24=True,
        adapt_dpam=True,
        adapt_det=True,
        bounded=False,
        tau_dpam=0.0,
        tau_det=0.0,
        w_vfid_24=0.0,
        use_so_aligned=False,
        dropout=0.20,
    ),
    "R4_asym_bounded": dict(
        qkv_layers=(0, 1, 2, 3),
        use_dpam_l24=True,
        adapt_dpam=True,
        adapt_det=True,
        bounded=True,
        tau_dpam=0.35,
        tau_det=0.30,
        w_vfid_24=0.30,
        use_so_aligned=False,
        dropout=0.20,
    ),
    "R5_asym_bounded_so2": dict(
        qkv_layers=(0, 1, 2, 3),
        use_dpam_l24=True,
        adapt_dpam=True,
        adapt_det=True,
        bounded=True,
        tau_dpam=0.35,
        tau_det=0.30,
        w_vfid_24=0.30,
        use_so_aligned=True,
        dropout=0.20,
    ),
}
VERDICT_CONFIGS["AsymCLIP"] = VERDICT_CONFIGS["R5_asym_bounded_so2"]


def trust_region_squash(d: torch.Tensor, tau: float) -> torch.Tensor:
    """Smooth zero-preserving spherical trust-region bound: ||out|| < tau strictly, J(0) = I."""
    if tau <= 0.0:
        return torch.zeros_like(d)
    norm_sq = (d * d).sum(dim=-1, keepdim=True)
    return d * (float(tau) / torch.sqrt(norm_sq + float(tau * tau)))


class WoodburyCayleySOAdapter(nn.Module):
    """Static low-rank exact SO(D) orthogonal text-anchor rotation via Woodbury-Cayley transform.

    For head h in {0: DPAM-L24, 1: Global CLS}:
      S_h = B_h K_h B_h^T (skew-symmetric),   R_h = (I + S_h)(I - S_h)^{-1} in SO(D)
      R_h A_0 = A_0 + 2 B_h (I_{2r} - K_h B_h^T B_h)^{-1} K_h B_h^T A_0
    Guarantees exact unit-norm and normal-abnormal anchor separation preservation (||R a_1 - R a_0|| == ||a_1 - a_0||).
    """

    def __init__(
        self,
        dim: int = 768,
        rank: int = 16,
        max_angle_rad: float = 0.60,
        num_heads: int = 2,
        seed: int = 111,
    ):
        super().__init__()
        self.dim = int(dim)
        self.rank = int(rank)
        self.m = 2 * self.rank
        self.num_heads = int(num_heads)
        self.max_angle_rad = float(max_angle_rad)
        self.max_tan = float(math.tan(0.5 * self.max_angle_rad))

        rng = np.random.default_rng(seed)
        total_cols = self.num_heads * self.m
        if total_cols > self.dim:
            raise ValueError(f"num_heads * 2 * rank ({total_cols}) exceeds dim ({self.dim})")
        q, _ = np.linalg.qr(rng.standard_normal((self.dim, total_cols)).astype(np.float32))
        blocks = np.stack([q[:, h * self.m : (h + 1) * self.m] for h in range(self.num_heads)], axis=0)

        self.basis = nn.Parameter(torch.tensor(blocks, dtype=torch.float32))  # [H, D, 2r]
        self.raw_theta_base = nn.Parameter(torch.zeros(self.num_heads, self.rank, dtype=torch.float32))
        self.register_buffer("eye_m", torch.eye(self.m, dtype=torch.float32))

    def _unit_basis(self) -> torch.Tensor:
        return F.normalize(self.basis, dim=1, eps=1e-6)

    def forward_head(self, head_idx: int, anchor: torch.Tensor) -> torch.Tensor:
        """Rotate anchor `[B, D, 2]` -> `[B, D, 2]` with exact SO(D) matrix for `head_idx`."""
        bsz = anchor.shape[0]
        b_mat = self._unit_basis()[head_idx]  # [D, 2r]
        t = self.max_tan * torch.tanh(self.raw_theta_base[head_idx])  # [r]

        k_mat = t.new_zeros((self.m, self.m))
        idx = torch.arange(self.rank, device=t.device)
        k_mat[idx, self.rank + idx] = -t
        k_mat[self.rank + idx, idx] = t

        btb = torch.matmul(b_mat.t(), b_mat)  # [2r, 2r]
        lhs = self.eye_m - torch.matmul(k_mat, btb)  # [2r, 2r]

        proj = torch.matmul(b_mat.t()[None, :, :], anchor)  # [B, 2r, 2]
        rhs = torch.matmul(k_mat[None, :, :], proj)  # [B, 2r, 2]
        sol = torch.linalg.solve(lhs[None, :, :].expand(bsz, -1, -1), rhs)  # [B, 2r, 2]
        return anchor + 2.0 * torch.matmul(b_mat[None, :, :], sol)

    def orthogonality_loss(self) -> torch.Tensor:
        b = self._unit_basis()
        all_b = b.permute(1, 0, 2).reshape(self.dim, -1)
        gram = torch.matmul(all_b.t(), all_b)
        eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
        return (gram - eye).pow(2).mean()

    def base_reg_loss(self) -> torch.Tensor:
        return self.raw_theta_base.pow(2).mean()


class AsymCLIP(nn.Module):
    """AsymCLIP (and unified R1–R5 ablation model) on frozen vanilla CLIP ViT-L/14@518."""

    def __init__(self, cfg: dict | None = None, seed: int = 111):
        super().__init__()
        cfg = dict(VERDICT_CONFIGS["AsymCLIP"] if cfg is None else cfg)
        self.cfg = cfg
        self.qkv_layers = tuple(int(i) for i in cfg["qkv_layers"])
        self.use_dpam_l24 = bool(cfg["use_dpam_l24"])
        self.adapt_dpam = bool(cfg["adapt_dpam"])
        self.adapt_det = bool(cfg["adapt_det"])
        self.bounded = bool(cfg["bounded"])
        self.tau_dpam = float(cfg["tau_dpam"])
        self.tau_det = float(cfg["tau_det"])
        self.w_vfid_24 = float(cfg["w_vfid_24"])
        self.use_so_aligned = bool(cfg["use_so_aligned"])
        self.drop = nn.Dropout(p=float(cfg["dropout"]))

        self.num_streams = len(self.qkv_layers) + (1 if self.use_dpam_l24 else 0)
        self.stream_names = [f"QKV_L{(l + 1) * 6}" for l in self.qkv_layers] + (
            ["DPAM_L24"] if self.use_dpam_l24 else []
        )

        # 1. Free bias-free linear projections for unaligned pre-projection QKV-1024
        self.qkv_projs = nn.ModuleList([nn.Linear(1024, 768, bias=False) for _ in self.qkv_layers])
        for lin in self.qkv_projs:
            nn.init.xavier_uniform_(lin.weight)

        # 2. Already-aligned DPAM-L24 visual bottleneck (zero-initialized up-projection -> exact init identity)
        if self.use_dpam_l24 and self.adapt_dpam:
            self.dpam_down = nn.Linear(768, 128, bias=False)
            self.dpam_up = nn.Linear(128, 768, bias=False)
            nn.init.zeros_(self.dpam_up.weight)
        else:
            self.dpam_down = self.dpam_up = None

        # 3. Already-aligned Global CLS DET bottleneck + GELU + threshold bias
        if self.adapt_det:
            self.det_down = nn.Linear(768, 128, bias=False)
            self.det_up = nn.Linear(128, 768, bias=False)
            nn.init.zeros_(self.det_up.weight)
            self.det_bias = nn.Parameter(torch.zeros(1))
        else:
            self.det_down = self.det_up = self.det_bias = None

        # 4. Auxiliary 2-head static SO(768) rotation ONLY on the 2 bounded streams (0=DPAM_L24, 1=CLS)
        if self.use_so_aligned:
            if not self.use_dpam_l24:
                raise ValueError("use_so_aligned requires use_dpam_l24=True")
            self.prompt = WoodburyCayleySOAdapter(dim=768, rank=16, max_angle_rad=0.60, num_heads=2, seed=seed)
        else:
            self.prompt = None

        # 5. Per-stream calibration & fusion weights
        init_scales = [math.log(50.0)] * len(self.qkv_layers) + ([math.log(80.0)] if self.use_dpam_l24 else [])
        self.log_scale = nn.Parameter(torch.tensor(init_scales, dtype=torch.float32))
        self.logit_bias = nn.Parameter(torch.zeros(self.num_streams, dtype=torch.float32))
        self.base_alpha = nn.Parameter(torch.zeros(self.num_streams, dtype=torch.float32))

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        qkv4_b: torch.Tensor,   # [B, 4, 1369, 1024]
        vv24_b: torch.Tensor,   # [B, 1369, 768]
        cls_b: torch.Tensor,    # [B, 768]
        anc_b: torch.Tensor,    # [B, 768, 2]
        excl_r1: torch.Tensor | None = None,
        need_peers: bool = False,
    ):
        bsz = cls_b.shape[0]
        stream_logits = []
        stream_ancs = []
        stream_peers = []
        dpam_feat = None

        # Unaligned QKV-1024 streams (free linear alignment, no redundant static SO)
        for s_idx, l_id in enumerate(self.qkv_layers):
            q_l = qkv4_b[:, l_id]
            peer_sim = (
                compute_peer_sim(q_l, excl_r1, topk=SELFREF_DUAL_B["topk"], sim_temp=SELFREF_DUAL_B["sim_temp"])
                if (need_peers and excl_r1 is not None)
                else None
            )
            stream_peers.append(peer_sim)

            feat_l = F.normalize(self.qkv_projs[s_idx](self.drop(q_l)), dim=-1, eps=1e-12)
            stream_ancs.append(anc_b)

            scale_l = torch.exp(self.log_scale[s_idx].clamp(math.log(5.0), math.log(120.0)))
            raw_cos = torch.bmm(feat_l, anc_b)
            lg = torch.stack((raw_cos[:, :, 0] * scale_l, raw_cos[:, :, 1] * scale_l + self.logit_bias[s_idx]), dim=-1)
            stream_logits.append(lg.transpose(1, 2).reshape(bsz, 2, 37, 37))

        # Already-aligned DPAM-L24 stream (spherical trust-region + SO head 0)
        if self.use_dpam_l24:
            s_idx = len(self.qkv_layers)
            peer_24 = (
                compute_peer_sim(vv24_b, excl_r1, topk=SELFREF_DUAL_B["topk"], sim_temp=SELFREF_DUAL_B["sim_temp"])
                if (need_peers and excl_r1 is not None)
                else None
            )
            stream_peers.append(peer_24)

            if self.adapt_dpam:
                raw_d = self.dpam_up(self.drop(self.dpam_down(vv24_b)))
                d_24 = trust_region_squash(raw_d, self.tau_dpam) if self.bounded else raw_d
                dpam_feat = F.normalize(vv24_b + d_24, dim=-1, eps=1e-12)
            else:
                dpam_feat = vv24_b

            anc_24 = self.prompt.forward_head(0, anc_b) if self.prompt is not None else anc_b
            stream_ancs.append(anc_24)

            scale_24 = torch.exp(self.log_scale[s_idx].clamp(math.log(5.0), math.log(120.0)))
            raw_cos = torch.bmm(dpam_feat, anc_24)
            lg = torch.stack((raw_cos[:, :, 0] * scale_24, raw_cos[:, :, 1] * scale_24 + self.logit_bias[s_idx]), dim=-1)
            stream_logits.append(lg.transpose(1, 2).reshape(bsz, 2, 37, 37))

        # Already-aligned Global CLS DET head (spherical trust-region + GELU + SO head 1)
        if self.adapt_det:
            raw_det = self.det_up(self.drop(F.gelu(self.det_down(cls_b))))
            d_det = trust_region_squash(raw_det, self.tau_det) if self.bounded else raw_det
            det_feat = F.normalize(cls_b + d_det, dim=-1, eps=1e-12)
        else:
            det_feat = cls_b

        det_anc = self.prompt.forward_head(1, anc_b) if self.prompt is not None else anc_b
        weights = torch.softmax(self.base_alpha, dim=-1)
        return stream_logits, stream_ancs, stream_peers, dpam_feat, det_feat, det_anc, weights

    @torch.no_grad()
    def predict_maps_and_det(
        self,
        qkv4_b: torch.Tensor,
        vv24_b: torch.Tensor,
        cls_b: torch.Tensor,
        anc_b: torch.Tensor,
        excl_r1: torch.Tensor,
        sigma: float = 0.7,
        compute_dual_b: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Compute `raw_s07` (pure model, dual_b OFF), optional `db_s07` (+dual_b), and global `det_score`."""
        stream_logits, stream_ancs, stream_peers, dpam_feat, det_feat, det_anc, weights = self.forward(
            qkv4_b, vv24_b, cls_b, anc_b, excl_r1=excl_r1, need_peers=compute_dual_b
        )
        bsz = cls_b.shape[0]
        raw_map = 0.0
        db_map = 0.0 if compute_dual_b else None
        for k, lg in enumerate(stream_logits):
            ld = (lg[:, 1] - lg[:, 0]).reshape(bsz, -1)
            w_k = weights[k]
            raw_map = raw_map + w_k * smooth_to_518(ld.reshape(bsz, 1, 37, 37), sigma=sigma)
            if compute_dual_b:
                ld_sr = apply_bidirectional_selfref(
                    ld,
                    stream_peers[k],
                    alpha=SELFREF_DUAL_B["alpha"],
                    delta=SELFREF_DUAL_B["delta"],
                    beta=SELFREF_DUAL_B["beta"],
                    gate_slope=SELFREF_DUAL_B["gate_slope"],
                )
                db_map = db_map + w_k * smooth_to_518(ld_sr.reshape(bsz, 1, 37, 37), sigma=sigma)

        sc_det = torch.bmm(det_feat[:, None, :], det_anc)[:, 0, :]
        det_score = 0.5 * (sc_det[:, 1] - sc_det[:, 0] + 1.0)
        out = {
            "raw_map": raw_map,
            "det_score": det_score,
            "dpam_feat": dpam_feat,
            "det_feat": det_feat,
            "stream_ancs": stream_ancs,
            "det_anc": det_anc,
        }
        if db_map is not None:
            out["db_map"] = db_map
        return out

    def export_npz_arrays(self) -> dict[str, np.ndarray]:
        """Export portable float32 NumPy dict matching MindSpore/Ascend `.npz` key schema."""
        return {
            k: v.detach().cpu().numpy().astype(np.float32)
            for k, v in self.state_dict().items()
            if k != "prompt.eye_m"
        }


def build_asymclip(variant: str = "AsymCLIP", seed: int = 111) -> AsymCLIP:
    if variant not in VERDICT_CONFIGS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(VERDICT_CONFIGS)}")
    return AsymCLIP(VERDICT_CONFIGS[variant], seed=seed)


def save_checkpoint(model: AsymCLIP, path: str | Path, extra_meta: dict | None = None) -> None:
    """Save checkpoint as `.pt` (PyTorch) or `.npz` (cross-framework PyTorch <-> MindSpore)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".npz":
        np.savez(p, **model.export_npz_arrays())
        return
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "cfg": dict(model.cfg),
        "params": model.num_trainable_params(),
        "weights": torch.softmax(model.base_alpha, dim=-1).detach().cpu().numpy().tolist(),
        "scales": torch.exp(model.log_scale).detach().cpu().numpy().tolist(),
        "biases": model.logit_bias.detach().cpu().numpy().tolist(),
    }
    if extra_meta:
        payload.update(extra_meta)
    torch.save(payload, p)


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
    variant: str | None = None,
) -> AsymCLIP:
    """Load either a PyTorch `.pt` or Ascend/MindSpore `.npz` checkpoint into `AsymCLIP`."""
    p = Path(path)
    dev = torch.device(device)
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as z:
            arrays = {k: np.asarray(z[k], dtype=np.float32) for k in z.files}
        cfg = VERDICT_CONFIGS[variant or "AsymCLIP"]
        model = AsymCLIP(cfg).to(dev)
        sd = {k: torch.as_tensor(v, dtype=torch.float32, device=dev) for k, v in arrays.items()}
        if model.prompt is not None and "prompt.eye_m" not in sd:
            sd["prompt.eye_m"] = model.prompt.eye_m
        model.load_state_dict(sd, strict=True)
        model.eval()
        return model

    ckpt = torch.load(p, map_location=dev, weights_only=False)
    cfg = ckpt.get("cfg") or VERDICT_CONFIGS[variant or "AsymCLIP"]
    model = AsymCLIP(cfg).to(dev)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model
