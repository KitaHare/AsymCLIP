<div align="center">

# AsymCLIP: 面向冻结 CLIP 的空间感知非对称适配零样本异常检测

**Space-Aware Asymmetric Adaptation on Frozen Vanilla CLIP for Zero-Shot Industrial Anomaly Detection**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)
[![MindSpore](https://img.shields.io/badge/MindSpore-2.7.2%20(Ascend%20910B4)-2563EB.svg)](ascend_ms/)
[![Release](https://img.shields.io/badge/Checkpoints-v1.0.0-orange.svg)](https://github.com/KitaHare/AsymCLIP/releases/tag/v1.0.0)

</div>

**AsymCLIP** 是一个建立在 **100% 冻结、零内部改动原生 OpenAI CLIP ViT-L/14@518** 之上的轻量化零样本工业异常检测与定位框架（可训练参数仅 **3.59M**，权重文件 **14.36 MB**，不依赖任何编码器内部残差适配器权重）。支持 **PyTorch (CUDA/CPU)** 与 **华为昇腾 Ascend 910B4 / MindSpore 2.7.2** 原生训练与推理，跨框架同权重前向最大绝对误差 `< 5×10⁻⁵`。

> **核心研究主张**：在冻结 CLIP 的跨域零样本异常检测中，**不是所有特征都应获得相同的适配自由度**。应当依据特征当前是否已经进入 CLIP 图文联合语义空间，分配非对称的适配自由度：
> - 对**尚未对齐**的中间层 `QKV-1024` 局部特征（`L6/L12/L18/L24`），给予**高自由度无偏置线性投影**（`1024 → 768`），不强求保留尚未对齐的方向，也移除可被线性投影数学吸收的冗余静态旋转；
> - 对**已经对齐**的 `DPAM-L24` 语义局部特征与全局 `CLS` 特征，施加**低自由度球面信赖域有界残差**（$\|\Delta_{\text{dpam}}\| < 0.35$、$\|\Delta_{\text{cls}}\| < 0.30$）与源域正常像素余弦保真约束（`w_vfid = 0.30`），防止跨域表征漂移；
> - 仅在这两条不可被吸收的有界语义分支上，保留辅助性的 **2-头静态精确正交旋转 $SO(768)$**（Woodbury–Cayley 参数化，严格保持正负文本锚点间距 $\text{sepErr} < 4\times 10^{-7}$）。

---

## 架构总览

<p align="center">
  <img src="assets/arch_asymclip.png" alt="AsymCLIP Architecture" width="96%" />
</p>

### 模块与参数预算（总计 `3,588,144` 可训练参数 = `3.59M`）

| 组件 | 对应特征空间 | 适配机制 | 参数量 | 占比 |
| --- | --- | --- | ---: | ---: |
| **QKV-1024 局部投影** (`L6/12/18/24`) | 未进入联合空间 | 4 × 无偏置 `Linear(1024 → 768)` + L2 归一化 | 3,145,728 | 87.67% |
| **DPAM-L24 语义瓶颈** | 已进入联合空间 | 无偏置瓶颈 `768→128→768` + 球面信赖域 (`τ=0.35`) + 正常像素余弦保真 | 196,608 | 5.48% |
| **Global CLS 检测瓶颈** | 已进入联合空间 | 瓶颈 `768→128→768` + GELU + 球面信赖域 (`τ=0.30`) + 偏置 | 196,609 | 5.48% |
| **2-头静态 $SO(768)$ 旋转** | 仅作用于上述 2 条有界语义流 | 低秩 Woodbury–Cayley 正交旋转 (`rank=16`, `max_angle=0.60 rad`) | 49,184 | 1.37% |
| **5 路校准融合门控** | 5 路像素 logit | 每路可学习温度 `exp(log_scale)`、阈值 `logit_bias`、`softmax(base_alpha)` | 15 | <0.01% |
| **合计（CLIP 骨干 100% 冻结）** | 零内部适配器 | 导出权重仅 **14.36 MB** (`.npz` / `.pt`) | **3,588,144** | **100%** |

> **与相近工作的定位说明**：与本方法最接近的先例是 [CLIP-AD / SDP+](https://arxiv.org/abs/2311.00453)（冻结 CLIP 上的双路 QKV 线性投影 + V–V 去 FFN 融合），而非原版 AA-CLIP；正交微调 CLIP 亦有 [H-CLIP](https://openaccess.thecvf.com/content/CVPR2025/html/Peng_Parameter-efficient_Fine-tuning_in_Hyperspherical_Space_for_Open-vocabulary_Semantic_Segmentation_CVPR_2025_paper.html) 等先例。注意 AA-CLIP 同样冻结 CLIP 原始权重，区别在于 AA-CLIP 在编码器内部插入并训练了 12.6M 残差适配器，而 AsymCLIP 完全不修改冻结编码器内部计算图。

---

## 核心实验结果

<p align="center">
  <img src="assets/fig_benchmark_3ds.png" alt="AsymCLIP Benchmark & Mechanistic Progression" width="96%" />
</p>

> **评测口径说明**：所有结果均由 VisA 12 类（2,162 张图）零样本迁移评测，统一采用 `518×518` 双三次缩放输入与统一 `common bilinear > 0.5` 二值掩码；**主结果统一以关闭 `dual_b` 后处理的纯模型档 `raw_s07` 为准**，开启零参数双向自参考后处理 `+dual_b`（`db_s07`）单独分列，不混用档位取最优。`FPR@90/95` 基于离线类内 min-max 归一化后的分数计算，用于离线方法横向比较，不等同于产线固定阈值误报率。

### 1. MVTec AD（15 类，1,725 张图）统一口径横向对比

| 方法 | 可训练参数 | 评测档位 | Pixel AP | AUPRO@0.30 | Pixel AUROC | Image AUROC | Image AP | 纯 DET AUROC |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AnomalyCLIP (官方权重) | ~5.6M | 官方 | 34.54% | 85.28% | 91.07% | 91.55% | 96.36% | — |
| VCP-CLIP (官方权重) | ~10M+ | 官方 | **49.09%** | 87.65% | **92.11%** | — | — | — |
| AA-CLIP (原版复现) | 12.6M | 官方 | 46.36% | 88.07% | 91.62% | 90.35% | 95.74% | 84.21% |
| Fair SDP+ (`R2_sdp_plus`, 同源基线) | 3.15M | `raw_s07` | 47.77% | 87.61% | 91.61% | 91.51% | 96.13% | 86.15% |
| **AsymCLIP (PyTorch RTX 4070)** | **3.59M** | **`raw_s07` (主档)** | 48.55% | 87.79% | 91.75% | **93.33%** | **96.88%** | **90.20%** |
| **AsymCLIP (昇腾 910B4 原生重训)** | **3.59M** | **`raw_s07` (主档)** | 48.67% | 87.91% | 91.71% | 93.20% | 96.84% | 90.02% |
| AsymCLIP (昇腾 910B4 原生重训) | 3.59M | `db_s07` (+dual_b) | 48.63% | **88.45%** | 91.71% | 93.17% | 96.81% | 90.02% |

* 完整 15 类逐类明细见 [results/mvtec_ascend_per_class_raw_s07.csv](results/mvtec_ascend_per_class_raw_s07.csv) 与 [results/mvtec_ascend_per_class_db_s07.csv](results/mvtec_ascend_per_class_db_s07.csv)。
* 在 MVTec AD 上，AsymCLIP 相对同源 **Fair SDP+ (`R2`)** 将整图 AUROC 提升 `+1.69~1.82 pp`、纯 CLS 检测分支 AUROC 提升 `+3.87~4.05 pp`、像素 AP 提升 `+0.78~0.90 pp`；相对 **AA-CLIP** 仅用 **28.5%** 的可训练参数即实现整图 AUROC `+2.85~2.98 pp`、像素 AP `+2.19~2.31 pp`。

### 2. 全新未参与调优的工业域（MPDD 6 类 + BTAD 3 类）消融对照

所有 `R1–R5` 模型均在完全相同的冻结 CLIP 骨干、VisA 源域数据、分辨率与训练配方下同批配对训练，**MPDD 与 BTAD 均未参与任何调参迭代**（完整三数据集 CSV 见 [results/verdict_r1_r5_3datasets.csv](results/verdict_r1_r5_3datasets.csv)）：

| 消融档位 | 参数量 | 档位 | DPAM `dCos` | MPDD AP / PRO / iAUC | BTAD AP / PRO / iAUC | 双新域均值 AP / iAUC / 纯 DET | 双新域离线 `FPR@95` |
| --- | ---: | :---: | ---: | :---: | :---: | :---: | ---: |
| `R1_qkv4_only` | 3.15M | `raw_s07` | — | 26.36 / 86.72 / 68.28 | 50.88 / 76.69 / 84.66 | 38.62 / 76.47 / 67.70 | 63.46% |
| `R2_sdp_plus` (Fair SDP+) | 3.15M | `raw_s07` | 1.000 | **27.10** / **88.26** / 69.03 | 51.22 / 77.06 / 83.17 | 39.16 / 76.10 / 67.70 | 65.93% |
| `R3_unbounded_dual` | 3.54M | `raw_s07` | **0.116** ⚠️ | 25.80 / 86.85 / **76.43** | 50.66 / 76.68 / **91.47** | 38.23 / **83.95** / 80.66 | 56.89% |
| `R4_asym_bounded` (同参) | 3.54M | `raw_s07` | **0.940** | 26.68 / 87.56 / 75.47 | **52.35** / **77.21** / 90.50 | **39.51** / 82.99 / 81.63 | 60.36% |
| **`R5` (AsymCLIP)** | **3.59M** | **`raw_s07`** | **0.986** | 26.90 / 87.16 / 75.86 | 52.09 / 76.65 / 90.11 | **39.50** / 82.98 / **82.22** | **55.90%** |
| `R5` (AsymCLIP) | 3.59M | `db_s07` (+dual_b) | 0.986 | 28.87 / 88.47 / 77.70 | 53.11 / 79.88 / 90.82 | **40.99** / **84.26** / **82.22** | **50.57%** |

**消融核心现象**：
- **`R2 → R3`（无界微调的漂移代价）**：对已对齐的 DPAM-L24 与 CLS 做无界残差微调虽大幅提升整图检测（双新域 iAUC `+7.85 pp`），但 DPAM 与冻结 CLIP 的平均余弦相似度从 `1.000` 骤降至 `0.116`，导致双新域像素 AP 反降 `-0.93 pp`。
- **`R3 → R4`（同参数量下的信赖域纠偏）**：在**精确相同的 3.54M 参数量**下引入球面信赖域与正常像素保真后，DPAM 余弦从 `0.116` 拉回 `0.940`，双新域像素 AP 回升 **`+1.28 pp`**（超过 SDP+），同时代价是整图 AUROC 略降 `-0.96 pp`——直观体现了检测与定位之间的保真权衡。
- **`R4 → R5`（2-头 $SO(768)$）**：仅增加 49K 参数即可进一步改善 DPAM 余弦保真（`0.940 → 0.986`）、纯 DET AUROC（`81.63% → 82.22%`）并降低离线 `FPR@95`（`60.36% → 55.90%`）。
- **`+dual_b` 独立后处理**：在 MPDD+BTAD 上使像素 AP 再升 `+1.49 pp`、离线 `FPR@95` 降 `-5.33 pp`；在 MVTec AD 上使 AUPRO 升 `+0.54 pp` 但离线 `FPR@95` 略升 `+0.62 pp`，因此作为独立可开关的后处理模块提供。

### 3. PyTorch (RTX 4070) ↔ 华为昇腾 Ascend 910B4 (MindSpore 2.7.2) 跨框架对齐

同权重前向对齐日志存档于 [results/parity_pytorch_vs_ascend.json](results/parity_pytorch_vs_ascend.json)：

| 对齐项 | 最大绝对误差 (Max Abs Diff) | 验收结论 |
| --- | ---: | :---: |
| 文本锚点 `anchor [768, 2]` | `5.96 × 10⁻⁸` | 通过 |
| 全局 CLS 特征 `cls_768` | `8.79 × 10⁻⁷` | 通过 |
| 全局检测分数 `det_score` | `2.98 × 10⁻⁸` | 通过 |
| DPAM 局部特征 `vv24` | `2.27 × 10⁻⁵` | 通过 |
| 主热图 `raw_s07` / 后处理 `db_s07` | `4.86 × 10⁻⁵` / `4.29 × 10⁻⁵` | 通过 |
| 2-头 $SO(768)$ 正交等距误差 (`sepErr`) | `3.48 × 10⁻⁷` | 通过 |
| 2 步 NPU 反向梯度覆盖率 | `12/14` (step 1) → `14/14` (step 2) | 通过 |

---

## 预训练权重下载（GitHub Release `v1.0.0`）

为保持 Git 仓库轻量，预训练权重（单文件仅 **14.36 MB**）统一发布于 [Releases v1.0.0](https://github.com/KitaHare/AsymCLIP/releases/tag/v1.0.0)，且 `.npz` 与 `.pt` 可在 PyTorch / MindSpore 间无缝互读：

| 权重文件 | 训练平台 | 大小 | 下载链接 |
| --- | --- | ---: | --- |
| `asymclip_visa12_ascend.npz` | 华为昇腾 Ascend 910B4 / MindSpore 2.7.2（原生重训，推荐） | 14.36 MB | [Download `.npz`](https://github.com/KitaHare/AsymCLIP/releases/download/v1.0.0/asymclip_visa12_ascend.npz) |
| `asymclip_visa12_pytorch.pt` | NVIDIA RTX 4070 / PyTorch 2.7.1（同配置参考） | 14.36 MB | [Download `.pt`](https://github.com/KitaHare/AsymCLIP/releases/download/v1.0.0/asymclip_visa12_pytorch.pt) |

SHA-256 校验值见 [results/checkpoints_sha256.txt](results/checkpoints_sha256.txt)。

---

## 快速开始

### 1. 环境安装

```bash
git clone https://github.com/KitaHare/AsymCLIP.git
cd AsymCLIP
pip install -r requirements.txt
```

### 2. 下载冻结 CLIP 骨干（一次性）

从 OpenAI 官方链接下载原生未修改的 `ViT-L-14-336px.pt`（约 891 MB）：
- 下载地址：[`ViT-L-14-336px.pt`](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt)

将其转换为 518px 位置编码骨干（PyTorch 脚本也支持直接传入 `.pt` 实时转换；昇腾 MindSpore 需要转换后的 `.npz`）：

```bash
python scripts/prepare_backbone.py \
  --clip weights/ViT-L-14-336px.pt \
  --output weights/backbone_518.npz
```

### 3. 单图零样本推理 Demo

```bash
python scripts/demo_infer.py \
  --backbone weights/backbone_518.npz \
  --checkpoint checkpoints/asymclip_visa12_ascend.npz \
  --image path/to/test_image.png \
  --class-name "carpet" \
  --save-vis demo_output.png
# 加 `--dual-b` 可开启可选的零参数双向自参考后处理
```

### 4. 数据集索引与全量评测（MVTec AD / MPDD / BTAD）

```bash
# 1) 生成统一 meta_{dataset}.json（支持 mvtec / mpdd / btad / visa）
python scripts/prepare_datasets.py --dataset mvtec --dataset-dir data/mvtec_ad --out-root data

# 2) 在 MVTec AD 上评测（同时分别输出 raw_s07 主档与 db_s07 后处理档）
python scripts/eval.py \
  --backbone weights/backbone_518.npz \
  --checkpoint checkpoints/asymclip_visa12_ascend.npz \
  --dataset mvtec \
  --data-root data \
  --output runs/eval-mvtec
```

### 5. 从零复现训练（AsymCLIP 或 R1–R5 全套消融）

```bash
# 训练定版 AsymCLIP（VisA 12 类，12 epochs，导出 .pt 与跨框架 .npz）
python scripts/train.py \
  --variant AsymCLIP \
  --backbone weights/backbone_518.npz \
  --visa-root data/visa \
  --cache-dir runs/visa_cache \
  --output runs/asymclip-train

# 或一键同批配对训练全套 R1–R5 机理消融（含 Fair SDP+ R2、无界 R3、有界 R4、AsymCLIP R5）
python scripts/train.py \
  --variant all-r1-r5 \
  --backbone weights/backbone_518.npz \
  --visa-root data/visa \
  --cache-dir runs/visa_cache \
  --output runs/verdict-r1-r5
```

### 6. 华为昇腾 Ascend 910B4 / MindSpore 2.7.2 原生复现

纯 MindSpore 实现位于 [`ascend_ms/`](ascend_ms/)，运行时无需安装 PyTorch，内置精确偏置修正 `ExactAdamW` 与 12 步纯矩阵乘 Newton–Schulz 正交求逆：

```bash
BACKBONE_NPZ=/path/to/backbone_518.npz \
VISA_ROOT=/path/to/visa \
DATA_ROOT=/path/to/data \
bash ascend_ms/run_ascend.sh
```

### 7. 基线方法统一口径一键对比（AA-CLIP / VCP-CLIP / AnomalyCLIP / Fair SDP+）

[`baselines/`](baselines/) 目录提供不含第三方权重的独立 PyTorch 评测脚本，按 [baselines/README.md](baselines/README.md) 下载各官方权重后即可在完全相同的 `518×518` 指标口径下横向复现。

---

## 仓库目录结构

```text
AsymCLIP/
├── asymclip/                 # 独立 PyTorch 核心包（backbone / model / selfref / losses / metrics / data）
├── ascend_ms/                # 华为昇腾 Ascend 910B4 / MindSpore 2.7.2 原生实现与启动脚本
├── scripts/                  # 骨干转换、数据集索引、训练、评测与单图推理 Demo CLI
├── baselines/                # AA-CLIP / VCP-CLIP / AnomalyCLIP 统一 518px 对比评测脚本（无第三方权重）
├── assets/                   # 架构图、基准对比图与标准 CLIP BPE 词表
├── results/                  # 跨框架对齐日志、MVTec 逐类 CSV、三数据集 R1–R5 消融汇总与 SHA-256
├── requirements.txt          # PyTorch 环境依赖
└── requirements_mindspore.txt# MindSpore / Ascend 环境依赖
```

---

## 局限性与使用边界

- 本模型面向**跨域零样本异常检测**，对于复杂结构物体（如 MVTec 的 `cable`、`transistor`、`metal_nut`），定位精度仍有进一步提升空间；
- 评测中的 `FPR@90/95` 为离线类内归一化指标，实际产线部署需要结合具体工位标定固定阈值；
- 论文方法定位建议强调**按特征空间分配非对称适配自由度**及在未见域上对表征漂移的抑制作用，2-头静态 $SO(768)$ 与 `dual_b` 定位为辅助与后处理组件。

---

## 致谢

本仓库的基线对照与评测协议参考了以下优秀开源工作，在此表示感谢：
- [OpenAI CLIP](https://github.com/openai/CLIP)
- [CLIP-AD / SDP+](https://arxiv.org/abs/2311.00453)
- [AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP)
- [VCP-CLIP](https://github.com/xiaozhen228/VCP-CLIP)
- [AA-CLIP](https://github.com/Mwxinnn/AA-CLIP)
- [MindSpore](https://www.mindspore.cn/)

## 许可协议

本项目基于 [MIT License](LICENSE) 开源。
