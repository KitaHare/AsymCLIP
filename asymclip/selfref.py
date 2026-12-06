"""Zero-Parameter In-Image Self-Reference (`sr_red_only` / `dual_b`) and Gaussian Map Smoothing."""
from __future__ import annotations

import torch
import torch.nn.functional as F

SELFREF_DUAL_B = {
    "radius": 1,
    "topk": 25,
    "sim_temp": 20.0,
    "alpha": 0.35,
    "delta": 0.5,
    "beta": 0.50,
    "gate_slope": 10.0,
}

# Conservative redundancy-suppression-only variant (Q50 / sr_red_only): disables rarity boost (alpha=0)
SELFREF_Q50 = {
    **SELFREF_DUAL_B,
    "alpha": 0.0,
}


def make_excl_mask(grid_side: int = 37, radius: int = 1, device: torch.device | None = None) -> torch.Tensor:
    """Boolean `[N, N]` mask excluding the `(2*radius+1) x (2*radius+1)` local window around each patch."""
    coords = torch.arange(grid_side, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    cy = yy.reshape(-1)
    cx = xx.reshape(-1)
    return (cy[:, None] - cy[None, :]).abs().le(radius) & (cx[:, None] - cx[None, :]).abs().le(radius)


@torch.no_grad()
def compute_peer_sim(
    patches: torch.Tensor,
    excl_mask: torch.Tensor,
    topk: int = 25,
    sim_temp: float = 20.0,
) -> torch.Tensor:
    """Attention-weighted cosine similarity to distant Top-K intra-image visual peers `[B, N]`."""
    sim = torch.bmm(patches, patches.transpose(1, 2))  # [B, N, N]
    sim_masked = sim.masked_fill(excl_mask[None, :, :], -1e4)
    top_vals, _ = torch.topk(sim_masked, k=topk, dim=-1)  # [B, N, K]
    w_k = torch.softmax(top_vals * float(sim_temp), dim=-1)
    return (w_k * top_vals).sum(dim=-1)


def apply_bidirectional_selfref(
    scores: torch.Tensor,
    peer_sim: torch.Tensor,
    *,
    alpha: float = 0.35,
    delta: float = 0.5,
    beta: float = 0.50,
    gate_slope: float = 10.0,
) -> torch.Tensor:
    """Zero-parameter In-Image Self-Reference (`sr_red_only` when alpha=0, `dual_b` when alpha>0) on `[B, N]` scores:

        s_out = s - beta * g_red * ReLU(s - median(s)) + alpha * std(s) * ReLU(z_rarity - delta)
    """
    out = scores
    if beta > 0.0:
        med = scores.median(dim=1, keepdim=True).values
        sim_med = peer_sim.median(dim=1, keepdim=True).values
        g_red = torch.sigmoid(float(gate_slope) * (peer_sim - sim_med))
        out = out - float(beta) * g_red * F.relu(scores - med)
    if alpha > 0.0:
        rar = 1.0 - peer_sim
        rar_z = (rar - rar.mean(dim=1, keepdim=True)) / rar.std(dim=1, keepdim=True).clamp(min=1e-4)
        s_std = scores.std(dim=1, keepdim=True).clamp(min=0.5)
        out = out + float(alpha) * s_std * F.relu(rar_z - float(delta))
    return out


def gaussian_smooth_grid(patch_map: torch.Tensor, sigma: float = 0.7) -> torch.Tensor:
    """Separable 7x7 reflect-padded Gaussian smoothing on `[B, 1, G, G]` patch maps."""
    if sigma <= 0.0:
        return patch_map
    grid = torch.arange(-3, 4, dtype=patch_map.dtype, device=patch_map.device)
    gauss = torch.exp(-(grid ** 2) / (2.0 * float(sigma) * float(sigma)))
    gauss = gauss / gauss.sum()
    h, w = patch_map.shape[-2:]
    horiz = F.pad(patch_map, (3, 3, 0, 0), mode="reflect")
    horiz = sum(horiz[:, :, :, k : k + w] * gauss[k] for k in range(7))
    vert = F.pad(horiz, (0, 0, 3, 3), mode="reflect")
    return sum(vert[:, :, k : k + h, :] * gauss[k] for k in range(7))


def smooth_to_518(patch_map: torch.Tensor, side: int = 518, sigma: float = 0.7) -> torch.Tensor:
    """Smooth `[B, 1, 37, 37]` patch map and bilinearly upsample (`align_corners=True`) to `[B, side, side]`."""
    sm = gaussian_smooth_grid(patch_map, sigma=sigma)
    return F.interpolate(sm, size=(side, side), mode="bilinear", align_corners=True)[:, 0]
