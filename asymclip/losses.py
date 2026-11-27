"""AsymCLIP Training Losses: Log-Sum-Exp Focal+Dice, Detection CE, Normal Fidelity, and SO(768) Regularization."""
from __future__ import annotations

import torch
import torch.nn.functional as F

TRAIN_SIDE = 148


def stable_logprob_2class_seg_loss(log_p: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Exact log-probability Focal + per-image 2-class Dice loss on `[B, 2, H, W]` log-probabilities."""
    prob = log_p.exp().clamp(0.0, 1.0)
    log_pt = torch.where(mask > 0.5, log_p[:, 1:2], log_p[:, 0:1])
    pt = torch.where(mask > 0.5, prob[:, 1:2], prob[:, 0:1])
    focal = torch.mean(((1.0 - pt) ** 2) * (-log_pt))

    b = prob.shape[0]
    p_n = prob[:, 0].reshape(b, -1)
    p_a = prob[:, 1].reshape(b, -1)
    t_a = mask[:, 0].reshape(b, -1)
    t_n = 1.0 - t_a
    inter_n = (p_n * t_n).sum(dim=1)
    dice_n = 1.0 - (2.0 * inter_n + 1.0) / (p_n.sum(dim=1) + t_n.sum(dim=1) + 1.0)
    inter_a = (p_a * t_a).sum(dim=1)
    dice_a = 1.0 - (2.0 * inter_a + 1.0) / (p_a.sum(dim=1) + t_a.sum(dim=1) + 1.0)
    return focal + 0.5 * (dice_n.mean() + dice_a.mean())


def asymclip_loss(
    model,
    qkv4_b: torch.Tensor,
    vv24_b: torch.Tensor,
    cls_b: torch.Tensor,
    anc_b: torch.Tensor,
    mask_148: torch.Tensor,
    labels: torch.Tensor,
    excl_r1: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact AsymCLIP (and R1–R5 ablation) training objective."""
    stream_logits, stream_ancs, _, dpam_feat, det_feat, det_anc, _ = model(
        qkv4_b, vv24_b, cls_b, anc_b, excl_r1=excl_r1, need_peers=False
    )
    up_logits = [F.interpolate(lg, size=(TRAIN_SIDE, TRAIN_SIDE), mode="bilinear", align_corners=True) for lg in stream_logits]
    log_w = torch.log_softmax(model.base_alpha, dim=-1)
    stacked_logp = torch.stack([log_w[k] + F.log_softmax(up_logits[k], dim=1) for k in range(model.num_streams)], dim=0)
    log_p_fused = torch.logsumexp(stacked_logp, dim=0)

    fused_seg = stable_logprob_2class_seg_loss(log_p_fused, mask_148)
    aux_seg = sum(stable_logprob_2class_seg_loss(F.log_softmax(u, dim=1), mask_148) for u in up_logits) / model.num_streams
    loss = 2.0 * fused_seg + 2.0 * aux_seg

    # Global CLS image-level detection loss
    if model.adapt_det or (model.prompt is not None):
        det_logits = torch.bmm(det_feat[:, None, :], det_anc)[:, 0, :] * 100.0
        if model.det_bias is not None:
            det_logits = torch.stack((det_logits[:, 0], det_logits[:, 1] + model.det_bias), dim=-1)
        loss = loss + 0.5 * F.cross_entropy(det_logits, labels)

    # 2-head static SO(768) orthogonality & anchor fidelity regularization
    if model.prompt is not None:
        reg_so = 0.25 * model.prompt.orthogonality_loss() + 0.02 * model.prompt.base_reg_loss()
        fid = 0.5 * (stream_ancs[-1] - anc_b).pow(2).mean() + 0.25 * (det_anc - anc_b).pow(2).mean()
        loss = loss + reg_so + 0.05 * fid

    # Normal-pixel cosine fidelity on DPAM-L24
    w_vfid = float(model.w_vfid_24)
    if dpam_feat is not None and w_vfid > 0.0:
        mk37 = F.max_pool2d(mask_148, kernel_size=4, stride=4)
        norm_mask = (1.0 - mk37).reshape(mask_148.shape[0], -1)
        vfid_24 = ((1.0 - (dpam_feat * vv24_b).sum(dim=-1)) * norm_mask).sum() / norm_mask.sum().clamp(min=1.0)
        loss = loss + w_vfid * vfid_24

    return loss
