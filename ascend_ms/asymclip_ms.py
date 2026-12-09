"""Native MindSpore 2.7.2 / Huawei Ascend 910B4 AsymCLIP v2 Implementation (100% Self-Contained).

Implements:
  - 100% frozen unmodified OpenAI CLIP ViT-L/14@518 dual-path backbone (`VanillaCLIPVisionDualMS`, `VanillaCLIPTextMS`)
  - Locked AsymCLIP v2 head (3,538,960 deploy params, 12 FP32 tensors, ZERO SO(768) / ZERO VF loss):
      * 4 x bias-free Linear(1024 -> 768) on unaligned QKV-1024 (L6/L12/L18/L24)
      * Optional train-only 3x3 bounded local-contrast gate (`qkv_lc_beta`, +4,096 params, stripped at deployment)
      * Spherical trust-region bottlenecks on DPAM-L24 (tau=0.35) & Global CLS (tau=0.30)
  - Exact Ascend-safe 7x7 separable Gaussian smoothing + optional zero-parameter Self-Reference (`Q50` / `dual_b`)
  - Exact logsumexp 2-class Focal + Dice loss
"""
from __future__ import annotations

import math
import numpy as np
import mindspore as ms
from mindspore import nn, ops

SELF_REF_DUAL_B = dict(radius=1, topk=25, sim_temp=20.0, alpha=0.35, delta=0.5, beta=0.50, gate_slope=10.0)
SELF_REF_Q50 = dict(radius=1, topk=25, sim_temp=20.0, alpha=0.0, delta=0.5, beta=0.50, gate_slope=10.0)
_EXCL_MASK_CACHE: dict[tuple[int, int], ms.Tensor] = {}

DEPLOY_KEY_SHAPES: dict[str, tuple[int, ...]] = {
    "qkv_projs.0.weight": (768, 1024),
    "qkv_projs.1.weight": (768, 1024),
    "qkv_projs.2.weight": (768, 1024),
    "qkv_projs.3.weight": (768, 1024),
    "dpam_down.weight": (128, 768),
    "dpam_up.weight": (768, 128),
    "det_down.weight": (128, 768),
    "det_up.weight": (768, 128),
    "det_bias": (1,),
    "log_scale": (5,),
    "logit_bias": (5,),
    "base_alpha": (5,),
}


def weight(state, key: str, train: bool = False):
    return ms.Parameter(ms.Tensor(np.asarray(state[key], dtype=np.float32), dtype=ms.float32), requires_grad=train)


class Linear(nn.Cell):
    def __init__(self, state, prefix: str, *, bias: bool, train: bool = False):
        super().__init__()
        self.w = weight(state, prefix + ".weight", train)
        self.b = weight(state, prefix + ".bias", train) if bias else None

    def construct(self, x):
        y = ops.matmul(x, self.w.T)
        return y if self.b is None else y + self.b


class Norm(nn.Cell):
    def __init__(self, state, prefix: str):
        super().__init__()
        self.gamma = weight(state, prefix + ".weight")
        self.beta = weight(state, prefix + ".bias")
        self.ln = ops.LayerNorm(-1, -1, 1e-5)

    def construct(self, x):
        return self.ln(x, self.gamma, self.beta)[0]


def l2_norm(x):
    return ops.sqrt(ops.sum(x * x, dim=-1, keepdim=True))


def normalized(x):
    return x / ops.maximum(l2_norm(x), ms.Tensor(1e-12, x.dtype))


def _gelu(x):
    return 0.5 * x * (1.0 + ops.erf(x / math.sqrt(2.0)))


def _trust_region_squash(d, tau: float):
    if tau <= 0.0:
        return ops.zeros_like(d)
    norm_sq = ops.sum(d * d, dim=-1, keepdim=True)
    return d * (float(tau) / ops.sqrt(norm_sq + float(tau * tau)))


def local_high_ms(q):
    """Ascend-safe `q - mean_{3x3}(q)` with reflect padding (zero AvgPool2D/Conv2D FP32 drift)."""
    b, n, c = q.shape
    side = math.isqrt(n)
    if side * side != n:
        raise ValueError(f"Expected square patch grid N = G*G, got N={n}")
    centered = q - q[:, :1, :]
    grid = centered.transpose(0, 2, 1).reshape(b, c, side, side)
    p = ops.pad(grid, (1, 1, 1, 1), mode="reflect")
    acc = (
        p[:, :, 0:side, 0:side] + p[:, :, 0:side, 1 : side + 1] + p[:, :, 0:side, 2 : side + 2]
        + p[:, :, 1 : side + 1, 0:side] + p[:, :, 1 : side + 1, 1 : side + 1] + p[:, :, 1 : side + 1, 2 : side + 2]
        + p[:, :, 2 : side + 2, 0:side] + p[:, :, 2 : side + 2, 1 : side + 1] + p[:, :, 2 : side + 2, 2 : side + 2]
    ) / 9.0
    return centered - acc.reshape(b, c, n).transpose(0, 2, 1)


def _log_softmax(x, axis: int = 1):
    m = ops.stop_gradient(ops.max(x, axis=axis, keepdims=True)[0])
    y = x - m
    return y - ops.log(ops.sum(ops.exp(y), dim=axis, keepdim=True))


def _logsumexp(x, axis: int = 0):
    m = ops.stop_gradient(ops.max(x, axis=axis, keepdims=True)[0])
    out = m + ops.log(ops.sum(ops.exp(x - m), dim=axis, keepdim=True))
    return ops.squeeze(out, axis=axis)


def _get_excl_mask(grid_side: int, radius: int) -> ms.Tensor:
    key = (int(grid_side), int(radius))
    if key not in _EXCL_MASK_CACHE:
        coords = np.arange(grid_side, dtype=np.int32)
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        cy, cx = yy.reshape(-1), xx.reshape(-1)
        mask = (np.abs(cy[:, None] - cy[None, :]) <= radius) & (np.abs(cx[:, None] - cx[None, :]) <= radius)
        _EXCL_MASK_CACHE[key] = ms.Tensor(mask, dtype=ms.bool_)
    return _EXCL_MASK_CACHE[key]


def bidirectional_self_ref_scores(
    patches,
    score_flat,
    *,
    radius: int = 1,
    topk: int = 25,
    sim_temp: float = 20.0,
    alpha: float = 0.35,
    delta: float = 0.5,
    beta: float = 0.50,
    gate_slope: float = 10.0,
):
    """Zero-parameter In-Image Self-Reference (`sr_red_only` when alpha=0, `dual_b` when alpha>0) in Ascend-safe ops."""
    _, n, _ = patches.shape
    excl = _get_excl_mask(math.isqrt(n), radius)
    sim = ops.matmul(patches, patches.swapaxes(-1, -2))
    sim_masked = ops.where(excl[None, :, :], ms.Tensor(-1e4, sim.dtype), sim)
    top_sim, _ = ops.topk(sim_masked, topk)
    peer_sim = ops.sum(ops.softmax(top_sim * float(sim_temp), axis=-1) * top_sim, dim=-1)

    out = score_flat
    mid_idx = n // 2
    if beta > 0.0:
        sb_sorted, _ = ops.sort(score_flat, axis=-1)
        med = sb_sorted[:, mid_idx : mid_idx + 1]
        ps_sorted, _ = ops.sort(peer_sim, axis=-1)
        sim_med = ps_sorted[:, mid_idx : mid_idx + 1]
        g_red = ops.sigmoid(float(gate_slope) * (peer_sim - sim_med))
        out = out - float(beta) * g_red * ops.relu(score_flat - med)
    if alpha > 0.0:
        rar = 1.0 - peer_sim
        rar_mean = ops.mean(rar, axis=1, keep_dims=True)
        rar_var = ops.sum((rar - rar_mean) * (rar - rar_mean), dim=1, keepdim=True) / float(max(1, n - 1))
        rar_z = (rar - rar_mean) / ops.maximum(ops.sqrt(rar_var), ms.Tensor(1e-4, rar.dtype))
        sb_mean = ops.mean(score_flat, axis=1, keep_dims=True)
        sb_var = ops.sum((score_flat - sb_mean) * (score_flat - sb_mean), dim=1, keepdim=True) / float(max(1, n - 1))
        sb_std = ops.maximum(ops.sqrt(sb_var), ms.Tensor(0.5, score_flat.dtype))
        out = out + float(alpha) * sb_std * ops.relu(rar_z - float(delta))
    return out


def gaussian_smooth_37_sigma_ms(patch_map, sigma: float = 0.7):
    """Ascend-safe 7x7 reflect-padded separable Gaussian (zero Conv2D FP32 drift)."""
    if sigma <= 0.0:
        return patch_map
    grid = np.arange(-3, 4, dtype=np.float32)
    gauss = np.exp(-(grid ** 2) / (2.0 * float(sigma) * float(sigma)))
    gauss /= gauss.sum()
    h, w = patch_map.shape[-2:]
    horiz = ops.pad(patch_map, (3, 3, 0, 0), mode="reflect")
    horiz = sum(horiz[:, :, :, k : k + w] * float(a) for k, a in enumerate(gauss))
    vert = ops.pad(horiz, (0, 0, 3, 3), mode="reflect")
    return sum(vert[:, :, k : k + h, :] * float(a) for k, a in enumerate(gauss))


def smooth_to_518_ms(patch_map, side: int = 518, sigma: float = 0.7):
    sm = gaussian_smooth_37_sigma_ms(patch_map, sigma=sigma)
    return ops.interpolate(sm, size=(side, side), mode="bilinear", align_corners=True)[:, 0]


class VanillaDualBlockMS(nn.Cell):
    def __init__(self, state, prefix: str, width: int):
        super().__init__()
        self.width = width
        self.heads = width // 64
        self.norm1 = Norm(state, prefix + ".ln_1")
        self.norm2 = Norm(state, prefix + ".ln_2")
        self.qkv_w = weight(state, prefix + ".attn.in_proj_weight")
        self.qkv_b = weight(state, prefix + ".attn.in_proj_bias")
        self.out = Linear(state, prefix + ".attn.out_proj", bias=True)
        self.fc = Linear(state, prefix + ".mlp.c_fc", bias=True)
        self.proj = Linear(state, prefix + ".mlp.c_proj", bias=True)

    def forward_qkv(self, x, mask=None):
        b, n, d = x.shape
        packed = ops.matmul(self.norm1(x), self.qkv_w.T) + self.qkv_b
        packed = packed.reshape(b, n, 3, self.heads, 64).transpose(2, 0, 3, 1, 4)
        q, k, v = packed[0], packed[1], packed[2]
        scores = ops.matmul(q * 0.125, k.swapaxes(-1, -2))
        if mask is not None:
            scores = scores + mask
        ctx = ops.matmul(ops.softmax(scores, axis=-1), v)
        x = x + self.out(ctx.transpose(0, 2, 1, 3).reshape(b, n, d))
        z = _gelu(self.fc(self.norm2(x)))
        return x + self.proj(z)

    def forward_dpam(self, ord_x, mod_x):
        b, n, d = ord_x.shape
        packed = ops.matmul(self.norm1(ord_x), self.qkv_w.T) + self.qkv_b
        packed = packed.reshape(b, n, 3, self.heads, 64).transpose(2, 0, 3, 1, 4)
        q, k, v = packed[0], packed[1], packed[2]

        ctx_qkv = ops.matmul(ops.softmax(ops.matmul(q * 0.125, k.swapaxes(-1, -2)), axis=-1), v)
        ord_x = ord_x + self.out(ctx_qkv.transpose(0, 2, 1, 3).reshape(b, n, d))
        z = _gelu(self.fc(self.norm2(ord_x)))
        ord_x = ord_x + self.proj(z)

        ctx_vv = ops.matmul(ops.softmax(ops.matmul(v * 0.125, v.swapaxes(-1, -2)), axis=-1), v)
        mod_x = mod_x + self.out(ctx_vv.transpose(0, 2, 1, 3).reshape(b, n, d))
        return ord_x, mod_x


class VanillaCLIPVisionDualMS(nn.Cell):
    def __init__(self, backbone, vv_start_layer: int = 6):
        super().__init__()
        self.vv_start_layer = int(vv_start_layer)
        self.patch = weight(backbone, "visual.conv1.weight")
        self.cls = weight(backbone, "visual.class_embedding")
        self.pos = weight(backbone, "visual.positional_embedding")
        self.pre = Norm(backbone, "visual.ln_pre")
        self.post = Norm(backbone, "visual.ln_post")
        self.proj = weight(backbone, "visual.proj")
        self.blocks = nn.CellList([VanillaDualBlockMS(backbone, f"visual.transformer.resblocks.{i}", 1024) for i in range(24)])

    def construct(self, image):
        b, _, h, w = image.shape
        d = self.patch.shape[0]
        tiles = image.reshape(b, 3, h // 14, 14, w // 14, 14).transpose(0, 2, 4, 1, 3, 5)
        x = ops.matmul(tiles.reshape(b, (h // 14) * (w // 14), -1), self.patch.reshape(d, -1).T)
        cls = ops.broadcast_to(self.cls.reshape(1, 1, d), (b, 1, d))
        ordinary = self.pre(ops.concat((cls, x), axis=1) + self.pos)
        modified = ordinary
        qkv_taps = ()
        vv_l24_768 = None
        for idx, blk in enumerate(self.blocks, start=1):
            if idx < self.vv_start_layer:
                ordinary = blk.forward_qkv(ordinary)
                modified = ordinary
            else:
                ordinary, modified = blk.forward_dpam(ordinary, modified)
            if idx in (6, 12, 18, 24):
                qkv_taps = qkv_taps + (normalized(ordinary[:, 1:, :]),)
            if idx == 24:
                vv_l24_768 = normalized(ops.matmul(self.post(modified[:, 1:, :]), self.proj))
        cls_768 = normalized(ops.matmul(self.post(ordinary[:, 0, :]), self.proj))
        return ops.stack(qkv_taps, axis=1), vv_l24_768, cls_768


class VanillaCLIPTextMS(nn.Cell):
    def __init__(self, backbone):
        super().__init__()
        self.embed = weight(backbone, "token_embedding.weight")
        self.pos = weight(backbone, "positional_embedding")
        self.blocks = nn.CellList([VanillaDualBlockMS(backbone, f"transformer.resblocks.{i}", 768) for i in range(12)])
        self.post = Norm(backbone, "ln_final")
        self.text_proj = weight(backbone, "text_projection")
        self.mask = ms.Tensor(np.triu(np.full((77, 77), -np.inf, np.float32), k=1))

    def construct(self, tokens):
        x = ops.gather(self.embed, tokens, 0) + self.pos
        for blk in self.blocks:
            x = blk.forward_qkv(x, self.mask)
        x = self.post(x)
        eot = ops.argmax(tokens, dim=1).astype(ms.int32)
        ids = ops.stack((ops.arange(0, tokens.shape[0], 1, dtype=ms.int32), eot), axis=1)
        return normalized(ops.matmul(ops.gather_nd(x, ids), self.text_proj))


def _xavier_uniform_np(out_dim: int, in_dim: int, rng: np.random.Generator) -> np.ndarray:
    limit = math.sqrt(6.0 / float(in_dim + out_dim))
    return rng.uniform(-limit, limit, size=(out_dim, in_dim)).astype(np.float32)


def _kaiming_uniform_np(out_dim: int, in_dim: int, rng: np.random.Generator) -> np.ndarray:
    bound = 1.0 / math.sqrt(float(in_dim))
    return rng.uniform(-bound, bound, size=(out_dim, in_dim)).astype(np.float32)


class AsymCLIPMS(nn.Cell):
    """Locked AsymCLIP v2 (3,538,960 deploy params, 12 FP32 keys) in native MindSpore 2.7.2."""

    def __init__(
        self,
        tau_dpam: float = 0.35,
        tau_det: float = 0.30,
        dropout: float = 0.20,
        use_train_gate: bool = False,
        seed: int = 111,
        bounded: bool = True,
    ):
        super().__init__()
        self.tau_dpam = float(tau_dpam)
        self.tau_det = float(tau_det)
        self.use_train_gate = bool(use_train_gate)
        self.bounded = bounded
        self.drop = nn.Dropout(p=float(dropout))
        rng = np.random.default_rng(seed)

        self.qkv_w0 = ms.Parameter(ms.Tensor(_xavier_uniform_np(768, 1024, rng)), name="qkv_projs.0.weight")
        self.qkv_w1 = ms.Parameter(ms.Tensor(_xavier_uniform_np(768, 1024, rng)), name="qkv_projs.1.weight")
        self.qkv_w2 = ms.Parameter(ms.Tensor(_xavier_uniform_np(768, 1024, rng)), name="qkv_projs.2.weight")
        self.qkv_w3 = ms.Parameter(ms.Tensor(_xavier_uniform_np(768, 1024, rng)), name="qkv_projs.3.weight")

        self.dpam_down_w = ms.Parameter(ms.Tensor(_kaiming_uniform_np(128, 768, rng)), name="dpam_down.weight")
        self.dpam_up_w = ms.Parameter(ms.Tensor(np.zeros((768, 128), dtype=np.float32)), name="dpam_up.weight")

        self.det_down_w = ms.Parameter(ms.Tensor(_kaiming_uniform_np(128, 768, rng)), name="det_down.weight")
        self.det_up_w = ms.Parameter(ms.Tensor(np.zeros((768, 128), dtype=np.float32)), name="det_up.weight")
        self.det_bias = ms.Parameter(ms.Tensor(np.zeros((1,), dtype=np.float32)), name="det_bias")

        init_scales = np.array([math.log(50.0)] * 4 + [math.log(80.0)], dtype=np.float32)
        self.log_scale = ms.Parameter(ms.Tensor(init_scales), name="log_scale")
        self.logit_bias = ms.Parameter(ms.Tensor(np.zeros((5,), dtype=np.float32)), name="logit_bias")
        self.base_alpha = ms.Parameter(ms.Tensor(np.zeros((5,), dtype=np.float32)), name="base_alpha")

        if self.use_train_gate:
            self.lc_b0 = ms.Parameter(ms.Tensor(np.zeros((1024,), dtype=np.float32)), name="qkv_lc_beta.0")
            self.lc_b1 = ms.Parameter(ms.Tensor(np.zeros((1024,), dtype=np.float32)), name="qkv_lc_beta.1")
            self.lc_b2 = ms.Parameter(ms.Tensor(np.zeros((1024,), dtype=np.float32)), name="qkv_lc_beta.2")
            self.lc_b3 = ms.Parameter(ms.Tensor(np.zeros((1024,), dtype=np.float32)), name="qkv_lc_beta.3")

    def construct(self, qkv4_b, vv24_b, cls_b, anc_b):
        bsz = cls_b.shape[0]
        scales = ops.exp(ops.clip_by_value(self.log_scale, ms.Tensor(math.log(5.0), ms.float32), ms.Tensor(math.log(120.0), ms.float32)))
        qkv_ws = (self.qkv_w0, self.qkv_w1, self.qkv_w2, self.qkv_w3)
        lc_bs = (self.lc_b0, self.lc_b1, self.lc_b2, self.lc_b3) if self.use_train_gate else None
        stream_logits = ()
        for s_idx in range(4):
            q_l = qkv4_b[:, s_idx]
            if lc_bs is not None:
                q_l = q_l + (0.5 * ops.tanh(lc_bs[s_idx])) * local_high_ms(q_l)
            feat_l = normalized(ops.matmul(self.drop(q_l), qkv_ws[s_idx].T))
            raw_cos = ops.matmul(feat_l, anc_b)
            sc = scales[s_idx]
            lg = ops.stack((raw_cos[:, :, 0] * sc, raw_cos[:, :, 1] * sc + self.logit_bias[s_idx]), axis=-1)
            stream_logits = stream_logits + (lg.transpose(0, 2, 1).reshape(bsz, 2, 37, 37),)

        d_24 = ops.matmul(self.drop(ops.matmul(vv24_b, self.dpam_down_w.T)), self.dpam_up_w.T)
        if self.bounded:
            d_24 = _trust_region_squash(d_24, self.tau_dpam)
        dpam_feat = normalized(vv24_b + d_24)
        raw_cos_24 = ops.matmul(dpam_feat, anc_b)
        sc_24 = scales[4]
        lg_24 = ops.stack((raw_cos_24[:, :, 0] * sc_24, raw_cos_24[:, :, 1] * sc_24 + self.logit_bias[4]), axis=-1)
        stream_logits = stream_logits + (lg_24.transpose(0, 2, 1).reshape(bsz, 2, 37, 37),)

        d_det = ops.matmul(self.drop(_gelu(ops.matmul(cls_b, self.det_down_w.T))), self.det_up_w.T)
        if self.bounded:
            d_det = _trust_region_squash(d_det, self.tau_det)
        det_feat = normalized(cls_b + d_det)

        return stream_logits, dpam_feat, det_feat, ops.softmax(self.base_alpha, axis=-1)

    def state_dict_np(self) -> dict[str, np.ndarray]:
        """Export exact 12-key FP32 deployment weights (train-only gate stripped)."""
        return {
            "qkv_projs.0.weight": self.qkv_w0.asnumpy().astype(np.float32),
            "qkv_projs.1.weight": self.qkv_w1.asnumpy().astype(np.float32),
            "qkv_projs.2.weight": self.qkv_w2.asnumpy().astype(np.float32),
            "qkv_projs.3.weight": self.qkv_w3.asnumpy().astype(np.float32),
            "dpam_down.weight": self.dpam_down_w.asnumpy().astype(np.float32),
            "dpam_up.weight": self.dpam_up_w.asnumpy().astype(np.float32),
            "det_down.weight": self.det_down_w.asnumpy().astype(np.float32),
            "det_up.weight": self.det_up_w.asnumpy().astype(np.float32),
            "det_bias": self.det_bias.asnumpy().astype(np.float32),
            "log_scale": self.log_scale.asnumpy().astype(np.float32),
            "logit_bias": self.logit_bias.asnumpy().astype(np.float32),
            "base_alpha": self.base_alpha.asnumpy().astype(np.float32),
        }

    def load_state_np(self, arrays: dict[str, np.ndarray]) -> None:
        if set(arrays) != set(DEPLOY_KEY_SHAPES):
            raise ValueError(
                f"AsymCLIP v2 12-key schema mismatch: missing={sorted(set(DEPLOY_KEY_SHAPES) - set(arrays))}, "
                f"extra={sorted(set(arrays) - set(DEPLOY_KEY_SHAPES))}"
            )
        mapping = {
            "qkv_projs.0.weight": self.qkv_w0,
            "qkv_projs.1.weight": self.qkv_w1,
            "qkv_projs.2.weight": self.qkv_w2,
            "qkv_projs.3.weight": self.qkv_w3,
            "dpam_down.weight": self.dpam_down_w,
            "dpam_up.weight": self.dpam_up_w,
            "det_down.weight": self.det_down_w,
            "det_up.weight": self.det_up_w,
            "det_bias": self.det_bias,
            "log_scale": self.log_scale,
            "logit_bias": self.logit_bias,
            "base_alpha": self.base_alpha,
        }
        for key, param in mapping.items():
            val = np.asarray(arrays[key], dtype=np.float32)
            if val.shape != tuple(param.shape) or not np.isfinite(val).all():
                raise ValueError(f"Invalid tensor for {key}: shape={val.shape}, expected={tuple(param.shape)}")
            param.set_data(ms.Tensor(val, dtype=ms.float32))


def stable_logprob_2class_seg_loss_ms(log_p, mask):
    prob = ops.clip_by_value(ops.exp(log_p), ms.Tensor(0.0, log_p.dtype), ms.Tensor(1.0, log_p.dtype))
    is_pos = mask > 0.5
    log_pt = ops.where(is_pos, log_p[:, 1:2], log_p[:, 0:1])
    pt = ops.where(is_pos, prob[:, 1:2], prob[:, 0:1])
    focal = ops.mean(((1.0 - pt) ** 2) * (-log_pt))

    b = prob.shape[0]
    p_n = prob[:, 0].reshape(b, -1)
    p_a = prob[:, 1].reshape(b, -1)
    t_a = mask[:, 0].reshape(b, -1)
    t_n = 1.0 - t_a
    dice_n = 1.0 - (2.0 * ops.sum(p_n * t_n, dim=1) + 1.0) / (ops.sum(p_n, dim=1) + ops.sum(t_n, dim=1) + 1.0)
    dice_a = 1.0 - (2.0 * ops.sum(p_a * t_a, dim=1) + 1.0) / (ops.sum(p_a, dim=1) + ops.sum(t_a, dim=1) + 1.0)
    return focal + 0.5 * (ops.mean(dice_n) + ops.mean(dice_a))


def compute_asymclip_maps_ms(stream_logits, qkv4_b, vv24_b, weights, sigma: float = 0.7):
    """Compute primary `raw_s07`, optional `sr_red_only` (Q50), and optional `db_s07` (`dual_b`)."""
    b = stream_logits[0].shape[0]
    raw_acc, q50_acc, db_acc = 0.0, 0.0, 0.0
    for k in range(5):
        lg = stream_logits[k]
        ld = (lg[:, 1] - lg[:, 0]).reshape(b, -1)
        patches_k = qkv4_b[:, k] if k < 4 else vv24_b
        ld_q50 = bidirectional_self_ref_scores(patches_k, ld, **SELF_REF_Q50)
        ld_db = bidirectional_self_ref_scores(patches_k, ld, **SELF_REF_DUAL_B)
        w_k = weights[k]
        raw_acc = raw_acc + w_k * smooth_to_518_ms(ld.reshape(b, 1, 37, 37), side=518, sigma=sigma)
        q50_acc = q50_acc + w_k * smooth_to_518_ms(ld_q50.reshape(b, 1, 37, 37), side=518, sigma=sigma)
        db_acc = db_acc + w_k * smooth_to_518_ms(ld_db.reshape(b, 1, 37, 37), side=518, sigma=sigma)
    return raw_acc, q50_acc, db_acc
