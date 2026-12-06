# Changelog

All notable changes to **AsymCLIP** are documented in this file.

---

## [v2.0.0] - 2026-12-06

### Architectural Simplification & New Regularization (`Pure A / B-off`)
Based on full-source 3-seed 2×2 causal ablations (`T12` / `T13`), `v2.0.0` simplifies the architecture while outperforming `v1.0.0` across all six bidirectional headline metrics:

- **Removed `SO(768)` Text Rotation**: Removed `WoodburyCayleySOAdapter` (PyTorch) and `AlignedTwoHeadSOAdapter` + 12-step Newton–Schulz matrix inverse (MindSpore/Ascend). Causal disentanglement showed the `DET` head remained near-identity (`0.02°–0.11°`, `< 0.04 pp`), while the `DPAM` single-head rotation failed to transfer its single-stream ranking gain to the final fused heatmap (forward 14px ring AUROC `−0.202 pp`, 0/3 positive seeds).
- **Removed Normal-Pixel Cosine Fidelity Loss (`w_vfid`)**: Without `SO(768)`, the spherical trust-region bound (`tau_dpam=0.35`) alone stabilizes `DPAM-L24` cosine similarity at `0.939 / 0.942` (vs `0.103 / 0.170` unbounded); adding `w_vfid=0.30` brought near-zero geometry gain and slightly hurt AUPRO/iAUROC.
- **Added Train-Only 3×3 Local-Contrast Gate (`B-off`)**: Added a zero-initialized channel-wise bounded local-contrast gate `x_l = q_l + 0.5 * tanh(beta_l) * (q_l - mean_{3x3}(q_l))` (`+4,096` training parameters) on the four `QKV-1024` streams during training, strictly stripped at deployment (`0` extra inference parameters or latency; measured paired RTX 4070 delta `−0.48 ms` mean).
- **Smaller 12-Key Deployment Schema**: Deployable head reduced from `3,588,144` params (`14` tensors, `14.36 MB`) to **`3,538,960`** params (`12` FP32 tensors, **`14.16 MB`**).
- **Added Optional `Q50 (sr_red_only)` Readout**: Exposed the conservative redundancy-suppression-only (`alpha=0, beta=0.50`) zero-parameter readout alongside `raw_s07` (primary) and `db_s07` (`dual_b`).
- **Bidirectional CLI Support**: Extended `scripts/train.py` and `scripts/eval.py` to support both forward (`VisA → MVTec/MPDD/BTAD`) and reverse (`MVTec → VisA`) directions natively.

### Performance Comparison: `v2.0.0` vs `v1.0.0` (Full-Source 3-Seed `111/222/333`, `raw_s07` Primary)

| Target | `v1.0.0 (R5, 3.59M)` `AP / PRO / iAUC` (%) | **`v2.0.0 (Pure A, 3.54M)`** `AP / PRO / iAUC` (%) | `v2 − v1` (pp) |
| --- | ---: | ---: | ---: |
| VisA → MVTec (15 classes) | 48.57 / 87.84 / 93.17 | **48.70 / 88.04 / 93.15** | `+0.13 / +0.20 / −0.02` |
| VisA → MPDD (6 classes) | 26.98 / 87.43 / 75.33 | **27.22 / 88.39 / 75.61** | `+0.24 / +0.96 / +0.28` |
| VisA → BTAD (3 classes) | 51.95 / 77.44 / 89.78 | **51.92 / 78.50 / 90.34** | `−0.03 / +1.06 / +0.56` |
| **Forward 3-DS Equal Mean** | 42.50 / 84.23 / 86.10 | **42.61 / 84.98 / 86.36** | **`+0.11 / +0.75 / +0.26`** |
| **Reverse MVTec → VisA** | 28.46 / 87.18 / 84.49 | **29.04 / 87.92 / 84.66** | **`+0.58 / +0.74 / +0.17`** |

### Ascend 910B4 / MindSpore 2.7.2 Verification Upgrade
- Expanded real-hardware Ascend 910B4 evaluation from MVTec-only (`v1.0.0`) to all three forward libraries (**2,924 images, 24 classes**, `MVTec + MPDD + BTAD`) across all three readouts (`raw_s07 / sr_red_only / db_s07`).
- Achieved `≤ 1.14×10⁻⁵` head parity (`same_PyTorch_features`, `det_score = 0.0`) and `≤ 0.001366 pp` maximum macro metric delta across all 27 `(dataset × mode × metric)` entries at `7.29 img/s` (`batch=8`, all 3 maps synchronized).

---

## [v1.0.0] - 2026-12-03 (Commit `de927a6`)

- Initial public release of AsymCLIP (`R5_asym_bounded_so2`, `3,588,144` params, 14 tensors) with 2-head static Woodbury–Cayley `SO(768)` rotation, `w_vfid=0.30`, PyTorch & native Huawei Ascend 910B4 / MindSpore 2.7.2 support, and unified `518×518` baseline evaluation scripts.
