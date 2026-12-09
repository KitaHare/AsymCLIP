# Unbounded residuals with the training gate on Ascend

This run changes the residual parameterization in the gated AsymCLIP model. Both residual branches are unbounded. The gate is active during training and discarded for inference. The existing CLI defaults select bounded residuals and the training gate.

The run used MindSpore 2.7.2 on one Ascend 910B4, the 518 px backbone, 2,162 source images from the VisA 1-class test split, seed 111, batch size 32 and 12 epochs. Final mean training loss was 0.9178. Evaluation used the 15 MVTec AD classes (1,725 images). The same checkpoint was evaluated on MPDD (458 images) and BTAD (741 images).

From the repository root, prepare the backbone and dataset indexes as described in the project README. Use a fresh checkpoint path. Keep the generated configuration JSON beside the checkpoint during evaluation.

```bash
out=runs/r3-gate-s111
python ascend_ms/train_eval_ascend.py --step train --device Ascend \
  --backbone weights/backbone_518.npz --visa-root data/visa \
  --checkpoint "$out/r3-gate.npz" --epochs 12 --batch-size 32 \
  --seed 111 --residual-mode unbounded
python ascend_ms/train_eval_ascend.py --step eval --device Ascend \
  --backbone weights/backbone_518.npz --checkpoint "$out/r3-gate.npz" \
  --data-root data --datasets mvtec mpdd btad --output "$out"
```

## Results

Both runs used seed 111 and the training gate. Differences use unrounded values. Values are macro-averages across classes for the primary `raw_s07` mode. The reference is the [existing Ascend evaluation](../w7c_v2_eval_ascend.json) and its [per-class tables](../ascend_per_class/). The BTAD run retained the original empty ground-truth masks.

| Dataset | Metric | Bounded v2 (%) | Unbounded (%) | Change (pp) |
|---|---|---:|---:|---:|
| MVTec AD | Pixel AP | 48.61 | 48.81 | +0.20 |
| MVTec AD | Pixel AUPRO (0.30) | 87.84 | 88.29 | +0.44 |
| MVTec AD | Pixel AUROC | 91.60 | 91.71 | +0.11 |
| MVTec AD | Image AUROC | 93.10 | 93.01 | -0.09 |
| MVTec AD | Image AP | 96.54 | 96.71 | +0.17 |
| MPDD | Pixel AP | 26.80 | 26.73 | -0.07 |
| MPDD | Pixel AUPRO (0.30) | 88.09 | 87.30 | -0.79 |
| MPDD | Pixel AUROC | 96.58 | 96.43 | -0.16 |
| MPDD | Image AUROC | 73.74 | 76.05 | +2.31 |
| MPDD | Image AP | 78.35 | 79.64 | +1.29 |
| BTAD | Pixel AP | 50.34 | 53.16 | +2.82 |
| BTAD | Pixel AUPRO (0.30) | 77.92 | 78.58 | +0.67 |
| BTAD | Pixel AUROC | 95.98 | 96.26 | +0.28 |
| BTAD | Image AUROC | 90.95 | 92.23 | +1.28 |
| BTAD | Image AP | 92.77 | 92.59 | -0.18 |

BTAD pixel AP, pixel AUPRO, and image AUROC increased while image AP declined. MPDD image AUROC improved while pixel AUPRO declined. Changes on MVTec were small. These comparisons cover one seed per dataset.
