"""AsymCLIP v2 Core Architecture & Mechanistic Ablation Variants (PyTorch).

Core thesis: Space-Aware Asymmetric Adaptation + Train-Only Local-Contrast Regularization
on 100% frozen unmodified vanilla CLIP ViT-L/14@518 (ZERO SO(768) text rotation, ZERO VF loss).
  1. Unaligned Pre-Projection Local Path (`QKV-1024`, L6/L12/L18/L24):
       - 4 x bias-free pure Linear(1024 -> 768) projections (3,145,728 deploy params)
       - Train-only channel-wise bounded 3x3 local-contrast gate (`qkv_lc_beta`, 4,096 params):
           x_l = q_l + (0.5 * tanh(beta_l)) * (q_l - mean_{3x3}(q_l))
         Active ONLY during training to regularize QKV projections; strictly STRIPPED at deployment
         (`B-off`, zero extra inference parameters or latency).
  2. Already-Aligned Semantic Path (`DPAM-L24` + Global `CLS`):
       - Spherical trust-region bounded bottlenecks (`tau_dpam=0.35`, `tau_det=0.30`; 393,217 params)
       - Preserves CLIP joint-space geometry directly via the spherical norm bound (no SO rotation or VF loss)
  3. Calibrated 5-Stream Logit Fusion (15 params):
       - Per-stream learnable `exp(log_scale)`, `logit_bias`, and `softmax(base_alpha)`

Deploy parameters of locked `AsymCLIP v2`: 3,538,960 (3.54M, 12 FP32 tensors, 14.16 MB).
Supports seamless cross-framework `.pt` <-> `.npz` checkpoint loading with MindSpore / Ascend 910B4.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .selfref import SELFREF_DUAL_B, SELFREF_Q50, apply_bidirectional_selfref, compute_peer_sim, smooth_to_518

DEPLOY_PARAM_KEYS: tuple[str, ...] = (
    "qkv_projs.0.weight",
    "qkv_projs.1.weight",
    "qkv_projs.2.weight",
    "qkv_projs.3.weight",
    "dpam_down.weight",
    "dpam_up.weight",
    "det_down.weight",
    "det_up.weight",
    "det_bias",
    "log_scale",
    "logit_bias",
    "base_alpha",
)
TRAIN_GATE_KEYS: tuple[str, ...] = tuple(f"qkv_lc_beta.{i}" for i in range(4))

# Mechanistic ablation ladder (R1 -> R2 Fair SDP+ -> R3 Unbounded -> R4 Bounded Base -> AsymCLIP v2)
VERDICT_CONFIGS: dict[str, dict] = {
    "R1_qkv4_only": dict(
        qkv_layers=(0, 1, 2, 3),
        use_dpam_l24=False,
        adapt_dpam=False,
        adapt_det=False,
        bounded=False,
        tau_dpam=0.0,
        tau_det=0.0,
        use_train_gate=False,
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
        use_train_gate=False,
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
        use_train_gate=False,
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
        use_train_gate=False,
        dropout=0.20,
    ),
    "AsymCLIP_v2": dict(
        qkv_layers=(0, 1, 2, 3),
        use_dpam_l24=True,
        adapt_dpam=True,
        adapt_det=True,
        bounded=True,
        tau_dpam=0.35,
        tau_det=0.30,
        use_train_gate=True,
        dropout=0.20,
    ),
}
VERDICT_CONFIGS["AsymCLIP"] = VERDICT_CONFIGS["AsymCLIP_v2"]


def trust_region_squash(d: torch.Tensor, tau: float) -> torch.Tensor:
    """Smooth zero-preserving spherical trust-region bound: ||out|| < tau strictly, J(0) = I."""
    if tau <= 0.0:
        return torch.zeros_like(d)
    norm_sq = (d * d).sum(dim=-1, keepdim=True)
    return d * (float(tau) / torch.sqrt(norm_sq + float(tau * tau)))


def local_high(q: torch.Tensor) -> torch.Tensor:
    """Compute `q - mean_{3x3}(q)` with reflect padding on a square `[B, G*G, C]` patch grid.

    Subtracts a constant spatial origin (`q[:, :1]`) first so FP32 DC components cancel exactly.
    """
    bsz, n, c = q.shape
    side = math.isqrt(n)
    if side * side != n:
        raise ValueError(f"Expected square patch grid N = G*G, got N={n}")
    centered = q - q[:, :1]
    grid = centered.transpose(1, 2).reshape(bsz, c, side, side)
    pooled = F.avg_pool2d(F.pad(grid, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
    return centered - pooled.flatten(2).transpose(1, 2)


class AsymCLIP(nn.Module):
    """AsymCLIP v2 (and R1–R4 mechanistic ablation ladder) on frozen vanilla CLIP ViT-L/14@518."""

    def __init__(self, cfg: dict | None = None, seed: int = 111):
        super().__init__()
        raw_cfg = dict(VERDICT_CONFIGS["AsymCLIP_v2"] if cfg is None else cfg)
        if raw_cfg.get("use_so_aligned", False):
            raise ValueError("AsymCLIP v2 removed SO(768) text rotation (`use_so_aligned=True` is unsupported).")
        self.cfg = {
            "qkv_layers": tuple(int(i) for i in raw_cfg["qkv_layers"]),
            "use_dpam_l24": bool(raw_cfg["use_dpam_l24"]),
            "adapt_dpam": bool(raw_cfg["adapt_dpam"]),
            "adapt_det": bool(raw_cfg["adapt_det"]),
            "bounded": bool(raw_cfg["bounded"]),
            "tau_dpam": float(raw_cfg["tau_dpam"]),
            "tau_det": float(raw_cfg["tau_det"]),
            "use_train_gate": bool(raw_cfg.get("use_train_gate", False)),
            "dropout": float(raw_cfg["dropout"]),
        }
        self.qkv_layers = self.cfg["qkv_layers"]
        self.use_dpam_l24 = self.cfg["use_dpam_l24"]
        self.adapt_dpam = self.cfg["adapt_dpam"]
        self.adapt_det = self.cfg["adapt_det"]
        self.bounded = self.cfg["bounded"]
        self.tau_dpam = self.cfg["tau_dpam"]
        self.tau_det = self.cfg["tau_det"]
        self.use_train_gate = self.cfg["use_train_gate"]
        self.drop = nn.Dropout(p=self.cfg["dropout"])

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

        # 4. Per-stream calibration & fusion weights
        init_scales = [math.log(50.0)] * len(self.qkv_layers) + ([math.log(80.0)] if self.use_dpam_l24 else [])
        self.log_scale = nn.Parameter(torch.tensor(init_scales, dtype=torch.float32))
        self.logit_bias = nn.Parameter(torch.zeros(self.num_streams, dtype=torch.float32))
        self.base_alpha = nn.Parameter(torch.zeros(self.num_streams, dtype=torch.float32))

        # 5. Train-only bounded 3x3 local-contrast gate on QKV-1024 (zero-initialized, stripped at deployment)
        if self.use_train_gate:
            self.qkv_lc_beta = nn.ParameterList(
                [nn.Parameter(torch.zeros(1024, dtype=torch.float32)) for _ in self.qkv_layers]
            )
        else:
            self.qkv_lc_beta = None

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def num_deploy_params(self) -> int:
        return sum(
            p.numel()
            for k, p in self.named_parameters()
            if p.requires_grad and not k.startswith("qkv_lc_beta.")
        )

    def strip_train_gate(self) -> "AsymCLIP":
        """Remove train-only `qkv_lc_beta` parameters in-place (`B-off` deployment graph, 3,538,960 params)."""
        self.qkv_lc_beta = None
        self.use_train_gate = False
        self.cfg["use_train_gate"] = False
        return self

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
        stream_peers = []
        dpam_feat = None

        # Unaligned QKV-1024 streams (optional train-only 3x3 local-contrast gate, stripped at deployment)
        for s_idx, l_id in enumerate(self.qkv_layers):
            q_l = qkv4_b[:, l_id]
            peer_sim = (
                compute_peer_sim(q_l, excl_r1, topk=SELFREF_DUAL_B["topk"], sim_temp=SELFREF_DUAL_B["sim_temp"])
                if (need_peers and excl_r1 is not None)
                else None
            )
            stream_peers.append(peer_sim)

            x_l = q_l
            if self.qkv_lc_beta is not None:
                beta_l = self.qkv_lc_beta[s_idx]
                x_l = q_l + (0.5 * torch.tanh(beta_l)) * local_high(q_l)

            feat_l = F.normalize(self.qkv_projs[s_idx](self.drop(x_l)), dim=-1, eps=1e-12)
            scale_l = torch.exp(self.log_scale[s_idx].clamp(math.log(5.0), math.log(120.0)))
            raw_cos = torch.bmm(feat_l, anc_b)
            lg = torch.stack((raw_cos[:, :, 0] * scale_l, raw_cos[:, :, 1] * scale_l + self.logit_bias[s_idx]), dim=-1)
            stream_logits.append(lg.transpose(1, 2).reshape(bsz, 2, 37, 37))

        # Already-aligned DPAM-L24 stream (spherical trust-region bounded residual, frozen text anchor)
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

            scale_24 = torch.exp(self.log_scale[s_idx].clamp(math.log(5.0), math.log(120.0)))
            raw_cos = torch.bmm(dpam_feat, anc_b)
            lg = torch.stack((raw_cos[:, :, 0] * scale_24, raw_cos[:, :, 1] * scale_24 + self.logit_bias[s_idx]), dim=-1)
            stream_logits.append(lg.transpose(1, 2).reshape(bsz, 2, 37, 37))

        # Already-aligned Global CLS DET head (spherical trust-region + GELU, frozen text anchor)
        if self.adapt_det:
            raw_det = self.det_up(self.drop(F.gelu(self.det_down(cls_b))))
            d_det = trust_region_squash(raw_det, self.tau_det) if self.bounded else raw_det
            det_feat = F.normalize(cls_b + d_det, dim=-1, eps=1e-12)
        else:
            det_feat = cls_b

        weights = torch.softmax(self.base_alpha, dim=-1)
        return stream_logits, stream_peers, dpam_feat, det_feat, weights

    @torch.no_grad()
    def predict_maps_and_det(
        self,
        qkv4_b: torch.Tensor,
        vv24_b: torch.Tensor,
        cls_b: torch.Tensor,
        anc_b: torch.Tensor,
        excl_r1: torch.Tensor | None = None,
        sigma: float = 0.7,
        compute_q50: bool = False,
        compute_dual_b: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Compute primary `raw_map` (`raw_s07`), optional `q50_map` (`sr_red_only`) / `db_map` (`db_s07`), and `det_score`."""
        need_peers = bool(compute_q50 or compute_dual_b)
        if need_peers and excl_r1 is None:
            raise ValueError("excl_r1 is required when compute_q50 or compute_dual_b is enabled.")

        stream_logits, stream_peers, dpam_feat, det_feat, weights = self.forward(
            qkv4_b, vv24_b, cls_b, anc_b, excl_r1=excl_r1, need_peers=need_peers
        )
        bsz = cls_b.shape[0]
        raw_map = 0.0
        q50_map = 0.0 if compute_q50 else None
        db_map = 0.0 if compute_dual_b else None

        for k, lg in enumerate(stream_logits):
            ld = (lg[:, 1] - lg[:, 0]).reshape(bsz, -1)
            w_k = weights[k]
            raw_map = raw_map + w_k * smooth_to_518(ld.reshape(bsz, 1, 37, 37), sigma=sigma)
            if compute_q50:
                ld_q50 = apply_bidirectional_selfref(
                    ld,
                    stream_peers[k],
                    alpha=SELFREF_Q50["alpha"],
                    delta=SELFREF_Q50["delta"],
                    beta=SELFREF_Q50["beta"],
                    gate_slope=SELFREF_Q50["gate_slope"],
                )
                q50_map = q50_map + w_k * smooth_to_518(ld_q50.reshape(bsz, 1, 37, 37), sigma=sigma)
            if compute_dual_b:
                ld_db = apply_bidirectional_selfref(
                    ld,
                    stream_peers[k],
                    alpha=SELFREF_DUAL_B["alpha"],
                    delta=SELFREF_DUAL_B["delta"],
                    beta=SELFREF_DUAL_B["beta"],
                    gate_slope=SELFREF_DUAL_B["gate_slope"],
                )
                db_map = db_map + w_k * smooth_to_518(ld_db.reshape(bsz, 1, 37, 37), sigma=sigma)

        sc_det = torch.bmm(det_feat[:, None, :], anc_b)[:, 0, :]
        det_score = 0.5 * (sc_det[:, 1] - sc_det[:, 0] + 1.0)
        out = {
            "raw_map": raw_map,
            "det_score": det_score,
            "dpam_feat": dpam_feat,
            "det_feat": det_feat,
        }
        if q50_map is not None:
            out["q50_map"] = q50_map
        if db_map is not None:
            out["db_map"] = db_map
        return out

    def export_deploy_state_dict(self) -> dict[str, torch.Tensor]:
        """Return clean deployment state dict with train-only `qkv_lc_beta.*` stripped (exact 12 FP32 tensors)."""
        return {
            k: v.detach().cpu().to(torch.float32)
            for k, v in self.state_dict().items()
            if not k.startswith("qkv_lc_beta.")
        }

    def export_npz_arrays(self) -> dict[str, np.ndarray]:
        """Export portable 12-key FP32 NumPy dict matching MindSpore / Ascend `.npz` schema."""
        return {k: v.numpy().astype(np.float32) for k, v in self.export_deploy_state_dict().items()}


def build_asymclip(variant: str = "AsymCLIP_v2", seed: int = 111) -> AsymCLIP:
    if variant not in VERDICT_CONFIGS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(VERDICT_CONFIGS)}")
    return AsymCLIP(VERDICT_CONFIGS[variant], seed=seed)


def save_checkpoint(
    model: AsymCLIP,
    path: str | Path,
    extra_meta: dict | None = None,
    strip_train_gate: bool = True,
) -> None:
    """Save checkpoint as `.pt` (PyTorch) or `.npz` (cross-framework 12-key FP32 PyTorch <-> MindSpore).

    By default (`strip_train_gate=True`), strips train-only `qkv_lc_beta.*` parameters to produce the
    canonical 12-key deployment artifact (`3,538,960` params, 14.16 MB).
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".npz":
        if not strip_train_gate:
            raise ValueError("Portable `.npz` deployment checkpoints always strip the train-only gate.")
        np.savez(p, **model.export_npz_arrays())
        return

    sd = model.export_deploy_state_dict() if strip_train_gate else {k: v.detach().cpu() for k, v in model.state_dict().items()}
    cfg = dict(model.cfg)
    if strip_train_gate:
        cfg["use_train_gate"] = False
    payload = {
        "state_dict": sd,
        "cfg": cfg,
        "params": sum(v.numel() for v in sd.values()),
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
    """Load a 12-key AsymCLIP v2 `.pt` or Ascend/MindSpore `.npz` checkpoint into `AsymCLIP` (deploy mode)."""
    p = Path(path)
    dev = torch.device(device)
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as z:
            arrays = {k: np.asarray(z[k], dtype=np.float32) for k in z.files}
        base_cfg = dict(VERDICT_CONFIGS[variant or "R4_asym_bounded"])
        base_cfg["use_train_gate"] = any(k.startswith("qkv_lc_beta.") for k in arrays)
        model = AsymCLIP(base_cfg).to(dev)
        sd = {k: torch.as_tensor(v, dtype=torch.float32, device=dev) for k, v in arrays.items()}
        model.load_state_dict(sd, strict=True)
        model.eval()
        return model

    ckpt = torch.load(p, map_location=dev, weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    cfg = dict(ckpt.get("cfg") or VERDICT_CONFIGS[variant or "R4_asym_bounded"])
    cfg["use_train_gate"] = any(k.startswith("qkv_lc_beta.") for k in sd)
    model = AsymCLIP(cfg).to(dev)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model
