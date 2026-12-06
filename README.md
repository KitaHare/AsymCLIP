<div align="center">

# AsymCLIP: 面向冻结 CLIP 的空间感知非对称适配零样本异常检测

**Space-Aware Asymmetric Adaptation with Train-Only Local-Contrast Regularization on Frozen Vanilla CLIP for Zero-Shot Industrial Anomaly Detection**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)
[![MindSpore](https://img.shields.io/badge/MindSpore-2.7.2%20(Ascend%20910B4)-2563EB.svg)](ascend_ms/)
[![Release](https://img.shields.io/badge/Checkpoints-v2.0.0-orange.svg)](https://github.com/KitaHare/AsymCLIP/releases/tag/v2.0.0)

</div>

**AsymCLIP** 是一个建立在 **100% 冻结、零内部可学习插层原生 OpenAI CLIP ViT-L/14@518** 之上的轻量化零样本工业异常检测与定位框架（部署头仅 **3,538,960** 参数 = **3.54M**、**12 个 FP32 张量**、权重文件 **14.16 MB**）。框架支持 **PyTorch (CUDA/CPU)** 与 **华为昇腾 Ascend 910B4 / MindSpore 2.7.2** 原生训练与推理，并已在昇腾 910B4 实机三库 2,924 张原图完成跨框架复验（27 项主指标宏偏差 `≤ 0.0014 pp`）。

> **核心研究主张**：在冻结 CLIP 的跨域零样本异常检测中，**不是所有特征都应获得相同的适配自由度**；应当依据特征是否已经进入 CLIP 图文联合语义空间分配非对称适配自由度，并通过可剥离的训练期局部对比正则强化未对齐局部流：
> - 对**尚未进入联合空间**的中间层 `QKV-1024` 局部特征（`L6/L12/L18/L24`），给予**高自由度无偏置线性投影**（`1024 → 768`），并在训练期前置零初始化、有界逐通道 `3×3` 局部对比门 $x_l = q_l + 0.5\tanh(\beta_l)\cdot(q_l - \overline{q}_{l,3\times 3})$（仅 `+4,096` 训练参数）；**部署导出时严格剥离该门控（`B-off`）**，保留线性投影学到的强局部对比表征且不增加任何推理算子与延迟；
> - 对**已经进入联合空间**的 `DPAM-L24` 语义局部特征与全局 `CLS` 特征，施加**低自由度球面信赖域有界残差**（$\|\Delta_{\text{dpam}}\| < 0.35$、$\|\Delta_{\text{cls}}\| < 0.30$），直接通过几何范数硬界阻止无界微调漂移（`dpam_cos` 从无界微调的 `0.103` 稳定保持在 `0.939`），文本锚点保持完全冻结。

---

## 架构总览

<p align="center">
  <img src="assets/arch_asymclip.png" alt="AsymCLIP Architecture" width="96%" />
</p>

### 模块与参数预算（部署总计 `3,538,960` 参数 = `3.54M`，12 个 FP32 张量）

| 组件 | 对应特征空间 | 适配机制 | 部署参数 | 训练额外参数 | 占比 |
| --- | --- | --- | ---: | ---: | ---: |
| **QKV-1024 局部投影** (`L6/12/18/24`) | 未进入联合空间 | 4 × 无偏置 `Linear(1024 → 768)` + L2 归一化 | 3,145,728 | — | 88.89% |
| **训练期 3×3 局部对比门 (`B-off`)** | 仅训练期作用于 QKV-1024 | 逐通道有界残差 `0.5·tanh(β)·(q − mean3×3(q))`（部署剥离） | **0** | +4,096 | **0% (部署零开销)** |
| **DPAM-L24 语义瓶颈** | 已进入联合空间 | 无偏置瓶颈 `768→128→768` + 球面信赖域 (`τ=0.35`) | 196,608 | — | 5.56% |
| **Global CLS 检测瓶颈** | 已进入联合空间 | 瓶颈 `768→128→768` + GELU + 球面信赖域 (`τ=0.30`) + 偏置 | 196,609 | — | 5.56% |
| **5 路校准融合门控** | 5 路像素 logit | 每路可学习温度 `exp(log_scale)`、阈值 `logit_bias`、`softmax(base_alpha)` | 15 | — | <0.01% |
| **合计（CLIP 骨干 100% 冻结）** | 零内部可学插层 | 导出 12 键 FP32 权重仅 **14.16 MB** (`.npz` / `.pt`) | **3,538,960** | +4,096 | **100%** |

> **与相近工作的定位说明**：与本方法最接近的先例是 [CLIP-AD / SDP+](https://arxiv.org/abs/2311.00453)（冻结 CLIP 上的双路 QKV 线性投影 + V–V 去 FFN 融合）。AA-CLIP 同样冻结 CLIP 原始权重，但会在编码器内部插入并训练 12.6M 残差适配器；AsymCLIP 完全不修改冻结编码器内部计算图。

---

## 核心实验结果

<p align="center">
  <img src="assets/fig_benchmark_3ds.png" alt="AsymCLIP Benchmark & Bidirectional Paired Gains" width="96%" />
</p>

> **统一评测口径**：正向采用全源 **VisA 12 类（2,162 张）** 训练、跨域零样本评测 **MVTec AD（15 类） / MPDD（6 类） / BTAD（3 类）**；反向采用全源 **MVTec 15 类（1,725 张）** 训练、零样本评测 **VisA 12 类**。所有方法统一 `518×518` 双三次输入与 `common bilinear > 0.5` 二值掩码；**唯一主成绩口径为无后处理的纯模型档 `raw_s07`**，零参数自参考后处理 `Q50 (sr_red_only)` 与 `dual_b (db_s07)` 单独分列，不混用档位择优。

### 1. 全源 3 种子双向配对主表（`111 / 222 / 333`，纯模型 `raw_s07` 主档）

表内绝对值为 3 种子均值 ± 样本标准差（%）；配对差为同种子先作差后平均（`pp`），完整 CSV 见 [results/v2_fullsource_3seed.csv](results/v2_fullsource_3seed.csv)：

| 迁移方向 | 读出档位 | Pixel AP (%) | AUPRO@0.30 (%) | Image AUROC (%) | `AsymCLIP − 同参无门基座` ΔAP / ΔPRO / ΔiAUC (pp) |
| --- | :---: | ---: | ---: | ---: | :---: |
| **VisA → 三库等权** | 配对无门基座 (`R4`) | 42.34 ± 0.38 | 84.32 ± 0.33 | 86.10 ± 0.39 | — |
| **VisA → 三库等权** | **`AsymCLIP raw` (主档)** | **42.61 ± 0.61** | **84.98 ± 0.31** | **86.36 ± 0.58** | **+0.272 / +0.651 / +0.267** |
| VisA → 三库等权 | `AsymCLIP + Q50` (可选零参) | 43.16 ± 0.55 | 85.51 ± 0.28 | 86.74 ± 0.64 | — |
| **MVTec → VisA** | 配对无门基座 (`R4`) | 28.35 ± 0.19 | 86.92 ± 0.16 | 84.43 ± 0.32 | — |
| **MVTec → VisA** | **`AsymCLIP raw` (主档)** | **29.04 ± 0.28** | **87.92 ± 0.16** | **84.66 ± 0.29** | **+0.692 / +0.996 / +0.230** |
| MVTec → VisA | `AsymCLIP + Q50` (可选零参) | 29.83 ± 0.27 | 88.46 ± 0.15 | 85.40 ± 0.22 | — |

- **分库明细（`raw_s07` 3 种子均值，%）**：
  - `MVTec`：`48.70 / 88.04 / 93.15`（相对同参无门基座 `+0.091 / +0.210 / +0.062 pp`）
  - `MPDD`：`27.22 / 88.39 / 75.61`（相对同参无门基座 `+0.323 / +0.789 / +0.360 pp`）
  - `BTAD`：`51.92 / 78.50 / 90.34`（相对同参无门基座 `+0.402 / +0.953 / +0.378 pp`）
  - `VisA`（反向）：`29.04 / 87.92 / 84.66`（相对同参无门基座 `+0.692 / +0.996 / +0.230 pp`）
- **局部缺陷对比度机理验证**：在全部异常图（3,014 张）的“真缺陷 vs 14px 正常环区” AUROC 评测中，训练期局部对比门将最终融合热图的环区 AUROC 在正/反向分别提升 **`+0.445 / +1.027 pp`**。
- **如实披露的单种子例外**：在全部 6 组（2 方向 × 3 种子）配对中，AUPRO 6/6 全正、Pixel AP 5/6 为正；唯一负例为正向 `seed 111` Pixel AP `−0.0265 pp`（MVTec `+0.146`、MPDD `+0.372`、BTAD `−0.598 pp`，同种子 AUPRO 仍为 `+0.662 pp`）。

### 2. 统一 `518×518` 三库横向对比与实测推理效率（VisA 源正向）

所有竞品均在同一 `518×518` `common bilinear` 口径与本机 RTX 4070 Laptop（FP32 无 TF32、`batch=1`）下复测，完整数据见 [results/v2_baselines_518_3ds.csv](results/v2_baselines_518_3ds.csv) 与 [results/v2_efficiency_benchmark.json](results/v2_efficiency_benchmark.json)：

| 方法 | 部署参 / 训练参 | 冻结编码器零插层 | MVTec `AP / PRO / iAUC` | MPDD `AP / PRO / iAUC` | BTAD `AP / PRO / iAUC` | **三库等权 `AP / PRO / iAUC`** |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| AnomalyCLIP (官方) | 0.04M / 5.56M | 否 | 34.54 / 85.28 / 91.55 | **28.03** / 87.87 / 73.66 | 41.99 / 74.97 / 89.12 | 34.85 / 82.71 / 84.78 |
| VCP-CLIP (官方) | 7.69M / 8.28M | 否 | **49.09** / 87.65 / — | 26.25 / **89.22** / — | 47.38 / **80.62** / — | 40.90 / **85.83** / — |
| AA-CLIP (复现 Ep15) | 12.58M / 12.58M | 否 | 46.36 / **88.07** / 90.35 | 25.31 / 88.11 / 65.95 | **53.68** / 79.11 / **94.18** | 41.78 / 85.09 / 83.49 |
| **`AsymCLIP` (`raw_s07`, 3 种子)** | **3.54M / 3.54M** | **是** | 48.70 / 88.04 / **93.15** | 27.22 / 88.39 / **75.61** | 51.92 / 78.50 / 90.34 | **42.61** / 84.98 / **86.36** |
| `AsymCLIP + Q50` (可选零参) | 3.54M / 3.54M | **是** | 48.80 / 88.25 / 93.07 | 28.18 / 88.88 / 76.33 | 52.49 / 79.40 / 90.81 | 43.16 / 85.51 / 86.74 |

- **同机部署零开销实测**（RTX 4070 Laptop，FP32 无 TF32，`batch=1`，50 次交错统计，含冻结视觉编码与热图读出）：
  - 配对无门基座：`215.38 ms` 均值 / `210.33 ms` 中位数（`1.480 GiB`）
  - **`AsymCLIP raw`**：**`214.90 ms` 均值 / `211.61 ms` 中位数**（`1.479 GiB`，逐轮配对差 `−0.48 ms` 均值 / `+0.05 ms` 中位数）
  - `AsymCLIP + Q50`：`218.82 / 213.70 ms`；`AsymCLIP + dual_b`：`219.69 / 215.90 ms`

### 3. 架构机理消融阶梯（`R1 → R2 → R3 → R4 → AsymCLIP`，`raw_s07`）

完整阶梯与因果消融见 [results/v2_ablation_summary.csv](results/v2_ablation_summary.csv)：

| 消融阶梯 | 核心机制 | 正向三库 `AP / PRO / iAUC` (%) | 反向 VisA `AP / PRO / iAUC` (%) | DPAM `cos` 正 / 反 |
| --- | --- | :---: | :---: | :---: |
| `R1_qkv4_only` (s111) | 仅未对齐 `QKV-4` 线性投影 | 41.51 / 83.63 / 81.31 | 27.37 / 86.19 / 79.59 | — / — |
| `R2_sdp_plus` (Fair SDP+, s111) | 叠加冻结 `DPAM-L24` | 41.74 / 84.02 / 81.23 | 27.80 / 87.43 / 80.07 | 1.000 / 1.000 |
| `R3_unbounded_dual` (s111) | 无界微调 `DPAM-L24` + `CLS` | 42.01 / 83.95 / 87.04 | 28.46 / 87.16 / 85.60 | **0.103 / 0.170** ⚠️ |
| `R4_asym_bounded` (无门基座, 3 种子) | 球面信赖域约束 `DPAM` & `CLS` | 42.34 / 84.32 / 86.10 | 28.35 / 86.92 / 84.43 | **0.939 / 0.942** |
| **`AsymCLIP` (3 种子)** | **+ 训练期 3×3 局部对比门（部署剥离）** | **42.61 / 84.98 / 86.36** | **29.04 / 87.92 / 84.66** | **0.939 / 0.942** |

- **`R2 → R3 → R4`**：无界适配虽提升整图检测，但使 `DPAM-L24` 与冻结 CLIP 的余弦相似度骤降至 `0.103 / 0.170`；引入球面信赖域后直接拉回 `0.939 / 0.942`，在保持强检测的同时修复定位几何。
- **`R4 → AsymCLIP`**：加入训练期 3×3 局部对比门并在部署时剥离，以零新增部署参数换取双向定位与检测的一致提升（AP `+0.272 / +0.692 pp`、AUPRO `+0.651 / +0.996 pp`、14px 环区 AUROC `+0.445 / +1.027 pp`）。

### 4. 华为昇腾 Ascend 910B4 / MindSpore 2.7.2 实机三库验收

使用锁定正向全源 **`visa s111`** 12 键权重（未择优换种子），在华为云 ModelArts **Ascend 910B4**（单卡 32 GB HBM）+ **MindSpore 2.7.2**（精确 FP32，关闭 HF32）上完成了双图对齐与 **MVTec / MPDD / BTAD 全部 24 类、2,924 张原图**现场编码复验：

- **12 键头跨框架对齐**（[w7c_v2_parity_ascend.json](results/w7c_v2_parity_ascend.json) · [w7c_v2_parity_diagnosis.json](results/w7c_v2_parity_diagnosis.json)）：
  - 同特征 12 键头 + 后处理（`same_PyTorch_features`）：12/12 项均 `< 5×10⁻⁵`，最大误差 **`1.14×10⁻⁵`**（`raw_s07 = 1.05×10⁻⁵`，`det_score = 0.0`）；
  - 端到端含冻结 24 层 CLIP 视觉编码器（`end_to_end`）：`det_score = 1.19×10⁻⁷`，`raw_s07` 最大误差 **`9.73×10⁻⁵`**（优于同机 MindSpore CPU 的 `1.13×10⁻⁴`，源于冻结 24 层 ViT-L/14 深层 FP32 归约顺序累积）。
- **三库 2,924 张实机复验汇总**（[w7c_v2_eval_ascend.json](results/w7c_v2_eval_ascend.json)，逐类表见 [results/ascend_per_class/](results/ascend_per_class/)）：

| 目标库（类 / 图） | 档位 | Ascend 910B4 `AP / PRO / iAUC` (%) | `Δ vs PyTorch (pp)` | 设备前向吞吐 (`batch=8`, 三档同步) |
| --- | :---: | :---: | :---: | ---: |
| **MVTec** (15 / 1,725) | `raw_s07` (主档) | **48.6108 / 87.8431 / 93.0969** | `+0.0000 / +0.0000 / −0.0014` | **7.20 img/s** |
| **MPDD** (6 / 458) | `raw_s07` (主档) | **26.8040 / 88.0909 / 73.7357** | `−0.0001 / −0.0000 /  0.0000` | **7.48 img/s** |
| **BTAD** (3 / 741) | `raw_s07` (主档) | **50.3394 / 77.9168 / 90.9527** | `+0.0001 / −0.0000 /  0.0000` | **7.40 img/s** |
| **三库等权均** (24 / 2,924) | `raw_s07` (主档) | **41.92 / 84.62 / 85.93** | **`+0.0000 / −0.0000 / −0.0005`** | **7.29 img/s** |
| 三库等权均 (24 / 2,924) | `sr_red_only` (Q50) | 42.53 / 85.18 / 86.13 | `+0.0001 / +0.0000 /  0.0000` | 同批同步读出 |
| 三库等权均 (24 / 2,924) | `db_s07` (`dual_b`) | 42.92 / 86.17 / 86.69 | `+0.0001 / +0.0000 /  0.0000` | 同批同步读出 |

全量 27 项主指标宏偏差最大仅 **`0.001366 pp`**（四位小数完全一致）。

---

## 预训练权重下载（12 键 FP32 `.npz`，PyTorch / MindSpore 通用）

全部 6 份全源 3 种子权重（单文件 **14.16 MB**，3,538,960 部署参数，PyTorch 与 MindSpore 逐比特通用）发布于 [GitHub Releases](https://github.com/KitaHare/AsymCLIP/releases/tag/v2.0.0)，SHA-256 校验值见 [results/checkpoints_sha256.txt](results/checkpoints_sha256.txt)：

| 权重文件 | 训练源 / 种子 | 大小 | 下载链接 |
| --- | --- | ---: | :---: |
| `AsymCLIP_v2_fullsource_visa_s111.npz` | VisA12 全源 · `seed 111`（昇腾 910B4 实机三库复验） | 14.16 MB | [Download](https://github.com/KitaHare/AsymCLIP/releases/download/v2.0.0/AsymCLIP_v2_fullsource_visa_s111.npz) |
| `AsymCLIP_v2_fullsource_visa_s222.npz` | VisA12 全源 · `seed 222` | 14.16 MB | [Download](https://github.com/KitaHare/AsymCLIP/releases/download/v2.0.0/AsymCLIP_v2_fullsource_visa_s222.npz) |
| `AsymCLIP_v2_fullsource_visa_s333.npz` | VisA12 全源 · `seed 333` | 14.16 MB | [Download](https://github.com/KitaHare/AsymCLIP/releases/download/v2.0.0/AsymCLIP_v2_fullsource_visa_s333.npz) |
| `AsymCLIP_v2_fullsource_mvtec_s111.npz` | MVTec15 全源 · `seed 111`（反向迁移） | 14.16 MB | [Download](https://github.com/KitaHare/AsymCLIP/releases/download/v2.0.0/AsymCLIP_v2_fullsource_mvtec_s111.npz) |
| `AsymCLIP_v2_fullsource_mvtec_s222.npz` | MVTec15 全源 · `seed 222`（反向迁移） | 14.16 MB | [Download](https://github.com/KitaHare/AsymCLIP/releases/download/v2.0.0/AsymCLIP_v2_fullsource_mvtec_s222.npz) |
| `AsymCLIP_v2_fullsource_mvtec_s333.npz` | MVTec15 全源 · `seed 333`（反向迁移） | 14.16 MB | [Download](https://github.com/KitaHare/AsymCLIP/releases/download/v2.0.0/AsymCLIP_v2_fullsource_mvtec_s333.npz) |

---

## 快速开始

### 1. 环境安装

```bash
git clone https://github.com/KitaHare/AsymCLIP.git
cd AsymCLIP
pip install -r requirements.txt
```

### 2. 下载并准备冻结 CLIP 骨干（一次性）

从 OpenAI 官方链接下载原生未修改的 [`ViT-L-14-336px.pt`](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt)（约 891 MB），转换为 518px 骨干：

```bash
python scripts/prepare_backbone.py \
  --clip weights/ViT-L-14-336px.pt \
  --output weights/backbone_518.npz
```

### 3. 单图零样本推理 Demo

```bash
python scripts/demo_infer.py \
  --backbone weights/backbone_518.npz \
  --checkpoint checkpoints/AsymCLIP_v2_fullsource_visa_s111.npz \
  --image path/to/test_image.png \
  --class-name "carpet" \
  --save-vis demo_output.png
# 可选零参数自参考后处理：--postproc q50 或 --postproc dual_b
```

### 4. 数据集索引与全量评测（MVTec AD / MPDD / BTAD / VisA）

```bash
# 1) 生成统一 meta_{dataset}.json（支持 mvtec / mpdd / btad / visa）
python scripts/prepare_datasets.py --dataset mvtec --dataset-dir data/mvtec_ad --out-root data

# 2) 全量评测（同时分列输出 raw_s07 主档、sr_red_only Q50 档与 db_s07 档）
python scripts/eval.py \
  --backbone weights/backbone_518.npz \
  --checkpoint checkpoints/AsymCLIP_v2_fullsource_visa_s111.npz \
  --dataset mvtec \
  --data-root data \
  --output runs/eval-mvtec
```

### 5. 从零复现训练（主模型或 `R1 → R4 → AsymCLIP` 消融阶梯）

```bash
# 训练 AsymCLIP（训练期自动启用 3×3 局部对比门，导出时自动剥离为 12 键 3.54M 权重）
python scripts/train.py \
  --variant AsymCLIP \
  --source visa \
  --source-root data/visa \
  --backbone weights/backbone_518.npz \
  --cache-dir runs/visa_cache \
  --output runs/asymclip-train

# 反向 MVTec -> VisA 训练（需先生成 data/meta_mvtec.json）
python scripts/train.py \
  --variant AsymCLIP \
  --source mvtec \
  --source-root data \
  --backbone weights/backbone_518.npz \
  --output runs/asymclip-mvtec
```

### 6. 华为昇腾 Ascend 910B4 / MindSpore 2.7.2 原生复现

纯 MindSpore 2.7.2 实现位于 [`ascend_ms/`](ascend_ms/)，运行时零 PyTorch 依赖，使用精确偏置修正 `ExactAdamW` 与 Ascend-safe 反射填充 3×3 训练门：

```bash
BACKBONE_NPZ=/path/to/backbone_518.npz \
VISA_ROOT=/path/to/visa \
DATA_ROOT=/path/to/data \
bash ascend_ms/run_ascend.sh
```

### 7. 基线方法统一 518px 口径对比

[`baselines/`](baselines/) 目录提供不含第三方权重的独立 PyTorch 评测脚本，按 [baselines/README.md](baselines/README.md) 下载各官方权重即可在完全相同的 `518×518` 口径下复现对比。

---

## 仓库目录结构

```text
AsymCLIP/
├── asymclip/                 # 独立 PyTorch 核心包（backbone / model / selfref / losses / metrics / data）
├── ascend_ms/                # 华为昇腾 Ascend 910B4 / MindSpore 2.7.2 原生 12 键实现与运行脚本
├── scripts/                  # 骨干转换、数据集索引、双向训练、四库评测与单图 Demo CLI
├── baselines/                # AA-CLIP / VCP-CLIP / AnomalyCLIP 统一 518px 对比评测脚本
├── assets/                   # 架构图、基准对比图与标准 CLIP BPE 词表
├── results/                  # 3 种子双向主表、同尺竞品表、消融表、昇腾实机对齐与三库逐类 CSV
├── CHANGELOG.md              # 版本演进与架构变更日志
├── requirements.txt          # PyTorch 环境依赖
└── requirements_mindspore.txt# MindSpore / Ascend 环境依赖
```

---

## 局限性与适用边界

- **跨库固定单阈值未解决**：评测中的 `FPR@90/95` 为离线类内归一化指标；在源域良品 5% 预算下直接固定单阈迁移跨库时仍存在明显漂移，产线部署需结合具体工位标定阈值；
- **单种子例外透明留档**：正向 `seed 111` 的三库 Pixel AP 相对无门基座为 `−0.0265 pp`（来自 BTAD `−0.598 pp`，同种子 AUPRO 仍 `+0.662 pp`），已在主表与结果文件如实记录；
- **复杂结构物体**：如 MVTec 的 `cable`、`transistor`、`metal_nut` 定位精度仍有提升空间；当前实证覆盖 4 个工业数据集（VisA / MVTec AD / MPDD / BTAD）。

---

## 版本日志

历史版本变更与架构演进详见 [CHANGELOG.md](CHANGELOG.md)。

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
