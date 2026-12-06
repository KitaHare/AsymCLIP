# 统一 518×518 基线对比评测脚本（不含第三方权重）

本目录提供与 **AsymCLIP** 完全同一套评测口径（`518×518` 输入、统一 `common bilinear > 0.5` 掩码、统一 `asymclip.metrics` 精确 `Pixel AP / AUPRO@0.30 / pAUROC / iAUROC / iAP / FPR@90/95%TPR`）的独立 PyTorch 评测脚本，便于横向复现对比。

> **说明**：本仓库**不包含任何第三方模型权重**，请从各原论文官方渠道下载对应 checkpoint 后运行下方命令。

## 1. 官方权重获取地址

| 基线方法 | 论文 / 官方仓库 | 所需权重文件 |
| --- | --- | --- |
| **OpenAI CLIP 骨干** | [openai/CLIP](https://github.com/openai/CLIP) | [`ViT-L-14-336px.pt`](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt) |
| **Fair SDP+ (`R2_sdp_plus`)** | 本仓库同源复现（对照 [CLIP-AD / SDP+](https://arxiv.org/abs/2311.00453)） | 使用 `scripts/train.py --variant R2_sdp_plus` 在同骨干同数据上训练 |
| **AA-CLIP** (CVPR 2025) | [Mwxinnn/AA-CLIP](https://github.com/Mwxinnn/AA-CLIP) | VisA 源域训练的适配器权重（`text_adapter` + `image_adapter`，支持 `.pth` 或 `.npz`） |
| **VCP-CLIP** (ECCV 2024) | [xiaozhen228/VCP-CLIP](https://github.com/xiaozhen228/VCP-CLIP) | 官方 VisA 权重 `train_visa.pth` |
| **AnomalyCLIP** (ICLR 2024) | [zqhang/AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP) | 官方 VisA 权重 `9_12_4_multiscale/epoch_15.pth` |

## 2. 一键统一口径对比命令

假设已按主 README 完成 `data/meta_mvtec.json` 索引（或 `meta_mpdd.json` / `meta_btad.json`）：

### (a) Fair SDP+（`R2_sdp_plus`，同骨干同数据同协议首要基线）

```bash
python scripts/train.py --variant R2_sdp_plus \
  --source visa --source-root data/visa --backbone weights/backbone_518.npz --output runs/r2-sdp-plus

python scripts/eval.py --variant R2_sdp_plus \
  --backbone weights/backbone_518.npz --checkpoint runs/r2-sdp-plus/R2_sdp_plus_visa_s111.pt \
  --dataset mvtec --data-root data --output runs/eval-sdp-plus
```

### (b) AA-CLIP（支持原版与叠加 `--dual-b` 后处理）

```bash
python baselines/eval_aaclip.py \
  --backbone weights/backbone_518.npz \
  --text-checkpoint path/to/text_adapter.npz \
  --vision-checkpoint path/to/vision_adapter.npz \
  --dataset mvtec --data-root data --output runs/eval-aaclip
# 若使用官方合并的 .pth 适配器权重，可用 `--adapter-pth path/to/adaptor.pth` 替代上面两个参数
# 添加 `--dual-b` 可单独测试叠加零参数双向自参考后处理
```

### (c) VCP-CLIP（直接读取 OpenAI `ViT-L-14-336px.pt` + 官方 `train_visa.pth`）

```bash
python baselines/eval_vcp_clip.py \
  --clip weights/ViT-L-14-336px.pt \
  --adapter path/to/train_visa.pth \
  --dataset mvtec --data-root data --output runs/eval-vcp
```

### (d) AnomalyCLIP（直接读取 OpenAI `ViT-L-14-336px.pt` + 官方 `epoch_15.pth`）

```bash
python baselines/eval_anomalyclip.py \
  --clip weights/ViT-L-14-336px.pt \
  --adapter path/to/9_12_4_multiscale/epoch_15.pth \
  --dataset mvtec --data-root data --output runs/eval-anomalyclip
```

## 3. 统一评测协议说明

- 所有方法统一使用 `518×518` 双三次缩放输入与 CLIP 均值方差归一化；
- 掩码统一采用原图 `> 0` 二值化（VCP-CLIP 原版为 `> 128`，脚本内已保留可对照）→ PIL `BILINEAR` 缩放至 `518×518` → `> 127` 二值化，避免因掩码边缘插值差异扭曲像素 AP；
- `AUPRO@0.30` 统一按 8 连通缺陷区域等权精确积分至 `FPR = 0.30` 后除以 `0.30`，同时输出 200 阈值 VCP 口径 `pixel_aupro_vcp200` 供与原论文表对照。
