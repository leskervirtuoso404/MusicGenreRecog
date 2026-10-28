# 基于预训练音频表征的音乐流派自动识别系统

给一段音频，输出它最可能属于哪几个流派以及对应置信度。

系统提供两条可对照的技术路线：**手工声学特征 + 传统分类器**（CPU 可跑、可解释），以及 **MERT 预训练表征 + 轻量分类头**（精度更高、需 GPU）。全部流程通过命令行完成，训练与评估可复现。

| 基准 | 最佳配置 | 准确率 | 宏平均 F1 |
|---|---|---:|---:|
| FMA medium（16 类，长尾） | 多层 embedding + MLP | **0.6758** | 0.4677 |
| FMA medium（16 类，长尾） | 多层 embedding + LogReg | 0.6633 | **0.4836** |
| GTZAN（10 类，均衡） | 多层 embedding + LogReg | **0.9099** | **0.9095** |

> 相关文档：[期中汇报材料](docs/midterm_report.md) ｜ [摇滚细分领域分析](docs/rock_subgenre_analysis.md)

---

## 目录

- [1. 环境准备](#1-环境准备)
- [2. 数据准备](#2-数据准备)
- [3. 首次运行](#3-首次运行)
- [4. 完整流程（路线 C：预训练表征）](#4-完整流程路线-c预训练表征)
- [5. 命令参考](#5-命令参考)
- [6. 配置文件](#6-配置文件)
- [7. 产物说明](#7-产物说明)
- [8. 常见问题](#8-常见问题)
- [9. 实验结果](#9-实验结果)
- [10. 项目结构](#10-项目结构)
- [11. 图像清单与来源](#11-图像清单与来源)

---

## 1. 环境准备

**Python ≥ 3.10**（本项目在 3.14 上验证）。安装依赖：

```bash
pip install torch transformers librosa soundfile soxr numpy pandas scikit-learn joblib matplotlib tqdm
```

如需 GPU 加速，请按本机 CUDA 版本安装对应轮子的 PyTorch，例如：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

验证 GPU 是否可用：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### Windows 用户注意

若使用虚拟环境，请显式调用虚拟环境解释器，否则可能命中系统 Python 而报 `ModuleNotFoundError: No module named 'soundfile'`：

```powershell
& '.venv\Scripts\python.exe' -m src.cli predict --audio song.mp3
```

下文所有命令中的 `python` 均指「项目虚拟环境的解释器」，且**必须在项目根目录执行**。

---

## 2. 数据准备

### 2.1 目录结构

系统默认从 `configs/default.yaml` 指定的位置读取数据：

```
dataset/
├── GTZAN/
│   └── genres/
│       ├── blues/       *.wav
│       ├── classical/   *.wav
│       └── ...          （共 10 个流派，各 100 首）
└── fma/
    ├── fma_medium/      000/ 001/ ... （25000 首 mp3）
    └── fma_metadata/
        └── tracks.csv
```

### 2.2 下载

两个脚本均支持断点续传、校验与解压：

```bash
# FMA medium（脚本会自动校验并解压）
python dataset/scripts/download_fma.py --subset medium

# GTZAN
python dataset/scripts/download_gtzan.py
```

可选：由 `fma_medium` 硬链接出 `fma_small`（不额外占空间，便于复现 small 子集实验）：

```bash
python dataset/scripts/download_fma.py --link-small
```

> 本项目默认只使用 `fma_medium` 与 `GTZAN`，`fma_small` 非必需。

### 2.3 生成统一清单

```bash
python -m src.cli build-manifest
```

产物：`runs/manifest.csv`，字段包括 `uid / dataset / path / label / label_norm / split / source_id / duration / readable`。

清单阶段会逐文件探测可解码性，自动剔除损坏文件（本项目 26000 条原始记录中剔除 210 条）。加 `--no-probe` 可跳过探测以加快速度，但后续特征提取可能因坏文件中断。

---

## 3. 首次运行

不依赖 GPU 的最小可用路径（以 GTZAN 手工特征基线为例）：

```bash
# 1) 生成清单
python -m src.cli build-manifest

# 2) 提取手工声学特征（CPU 多进程）
python -m src.cli cache-features --jobs 8

# 3) 训练与评估 GTZAN 5 折
python -m src.cli train-baseline --dataset gtzan --model hgb --kind handcrafted

# 4) 查看已保存的模型
python -m src.cli predict --list-models

# 5) 单曲识别
python -m src.cli predict \
  --audio "D:/music/song.mp3" \
  --model-path runs/models/handcrafted_gtzan_hgb.joblib \
  --topk 3
```

预期输出：

```text
文件     D:\music\song.mp3
模型     handcrafted_gtzan_hgb.joblib
       （特征 handcrafted / 数据集 gtzan / hgb）
切片数   10
预测结果：
  1. rock            62.31%
  2. metal           18.02%
  3. pop              8.74%
```

> 首次提取全量手工特征耗时较长（约 25 万切片）。可先加 `--limit 200` 跑一小批确认流程正常，再去掉该参数重跑全量。

---

## 4. 完整流程（路线 C：预训练表征）

### 4.1 单进程提取 embedding

```bash
# 单层（最后一层，768 维）
python -m src.cli cache-embeddings --backbone mert95 --device cuda:0

# 多层（第 6-12 层拼接，5376 维）
python -m src.cli cache-embeddings --backbone mert95 --layers 6-12 --device cuda:0
```

首次运行会自动从 HuggingFace 下载 MERT-v1-95M 权重（约数百 MB）。若 `models/MERT-v1-95M/` 已存在，则优先使用本地权重。

### 4.2 多进程分片并发（推荐）

单进程时 GPU 大部分时间在等 CPU 解码音频。按行号取模拆成多片、每个进程锁定同一张卡，可把 GPU 利用率拉到接近 100%：

```bash
# 三个终端分别执行，只有 shard-index 不同
python -m src.cli cache-embeddings --backbone mert95 --layers 6-12 --device cuda:0 --shard-index 0 --num-shards 3
python -m src.cli cache-embeddings --backbone mert95 --layers 6-12 --device cuda:0 --shard-index 1 --num-shards 3
python -m src.cli cache-embeddings --backbone mert95 --layers 6-12 --device cuda:0 --shard-index 2 --num-shards 3
```

各分片写入不同 `uid` 的文件，互不冲突；中断后重新执行即可断点续跑。

### 4.3 训练与评估

```bash
# 单层
python -m src.cli train-baseline --kind embed_mert95 --dataset both --model both

# 多层（注意 kind 必须与缓存目录名一致）
python -m src.cli train-baseline --kind embed_mert95_L6-12 --dataset both --model both
```

`--model both` 在 embedding 路线下会依次训练 `logreg` 与 `mlp`；在手工特征路线下为 `svm` 与 `hgb`。

### 4.4 用训练好的模型推理

```bash
python -m src.cli predict \
  --audio "D:/music/song.mp3" \
  --model-path runs/models/embed_mert95_L6-12_fma_mlp.joblib \
  --topk 5
```

模型文件内已保存特征来源、backbone、层号与类别列表，推理时会自动按相同口径提特征，无需手动指定 `--kind`。

### 4.5 跨数据集迁移

```bash
python -m src.cli transfer --kind embed_mert95 --model logreg --direction fma2gtzan
```

只在 `hiphop / pop / rock` 三个共有类上训练与评估，结果写入 `runs/reports/transfer_*.json`。

---

## 5. 命令参考

所有子命令均可加 `-h` 查看完整参数，例如 `python -m src.cli cache-embeddings -h`。

### `build-manifest`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--config` | `configs/default.yaml` | 配置文件路径 |
| `--out` | `runs/manifest.csv` | 输出清单路径 |
| `--no-probe` | 关闭 | 跳过可解码性探测 |

### `cache-features`（路线 A）

| 参数 | 默认 | 说明 |
|---|---|---|
| `--kind` | `handcrafted` | 缓存类别，决定输出子目录 |
| `--jobs` | CPU 核数 - 1 | 并行进程数 |
| `--limit` | 全部 | 仅处理清单前 N 条 |

### `cache-embeddings`（路线 C）

| 参数 | 默认 | 说明 |
|---|---|---|
| `--backbone` | `mert95` | 可选 `mert95` / `mert330` / `ast` |
| `--layers` | `last` | `last` / `mean` / `6-12`（拼接）/ `6,9,12`（拼接） |
| `--device` | 自动 | `cuda:0` / `cpu` |
| `--batch-size` | `16` | 显存不足时调小（如 8 或 4） |
| `--shard-index` | `0` | 当前分片序号（0-based） |
| `--num-shards` | `1` | 分片总数，>1 时按行号取模拆分 |
| `--limit` | 全部 | 仅处理清单前 N 条 |

`--layers` 与输出维度（MERT-95M，12 层 × 768）：

| 取值 | 含义 | 单切片维度 |
|---|---|---:|
| `last` | 仅最后一层 | 768 |
| `mean` | 各层时序均值再平均 | 768 |
| `6-12` | 第 6~12 层拼接 | 5376 |
| `6,9,12` | 指定层拼接 | 2304 |

### `train-baseline`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--dataset` | `both` | `fma` / `gtzan` / `both` |
| `--model` | `both` | `svm` / `hgb` / `logreg` / `mlp` / `both` |
| `--kind` | `handcrafted` | 特征来源，须与缓存目录名一致 |

训练产物：`runs/models/{kind}_{dataset}_{model}.joblib`；评估产物：`runs/reports/{kind}_{dataset}_{model}.json` 与混淆矩阵 PNG。

### `predict`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--audio` | — | 待识别音频路径（必填，或改用 `--list-models`） |
| `--model-path` | `runs/models/handcrafted_fma_svm.joblib` | 模型文件 |
| `--topk` | `3` | 输出前 k 个候选 |
| `--list-models` | 关闭 | 列出 `runs/models/` 下所有 `.joblib` |

### `transfer`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--direction` | `fma2gtzan` | `fma2gtzan` / `gtzan2fma` |
| `--kind` | `handcrafted` | 特征来源 |
| `--model` | `svm` | `svm` / `hgb` / `logreg` |

---

## 6. 配置文件

`configs/default.yaml`：

| 键 | 默认值 | 说明 |
|---|---|---|
| `seed` | `42` | 随机种子，保证可复现 |
| `paths.fma_audio` | `dataset/fma/fma_medium` | FMA 音频目录 |
| `paths.fma_tracks` | `dataset/fma/fma_metadata/tracks.csv` | FMA 元数据 |
| `paths.gtzan_audio` | `dataset/GTZAN/genres` | GTZAN 音频目录 |
| `paths.runs` | `runs` | 所有产物根目录 |
| `audio.sample_rate` | `22050` | 手工特征路线的采样率 |
| `audio.mono` | `true` | 单声道 |
| `audio.clip_seconds` | `30` | 单曲最长分析时长 |
| `audio.segment_seconds` | `3` | 切片长度 |
| `features.n_mels` | `128` | 梅尔滤波器数 |
| `features.n_fft` | `2048` | FFT 窗口大小 |
| `features.hop_length` | `512` | 帧移 |

所有相对路径均以**项目根目录**为基准解析。

> 注意：MERT 路线固定使用 24 kHz（模型要求），不受 `audio.sample_rate` 影响。

---

## 7. 产物说明

| 路径 | 内容 |
|---|---|
| `runs/manifest.csv` | 统一数据清单 |
| `runs/features/{kind}/{dataset}/{uid}.npy` | 每首曲目的切片特征矩阵，形状 `(n_segments, dim)` |
| `runs/models/{kind}_{dataset}_{model}.joblib` | 模型包（含特征来源、backbone、layers、类别列表、维度） |
| `runs/reports/*.json` | 评估指标（准确率、宏 F1、逐类指标、混淆矩阵） |
| `runs/reports/confusion_*.png` | 混淆矩阵图 |

**缓存按 `uid` 落盘**，已存在的文件会被自动跳过，因此支持断点续跑。

### 缓存复用注意事项

缓存目录名只编码 `backbone` 与 `layers`，**不包含切片长度**。若修改 `audio.segment_seconds`（例如 3 → 10），新旧特征会写入同一目录并被误认为已完成，从而混入不同口径的数据。修改切片配置前，请先更换 `--kind` 或手动迁移/清空对应缓存目录。

---

## 8. 常见问题

**`ModuleNotFoundError: No module named 'soundfile'`**
命中了系统 Python。改用虚拟环境解释器：`& '.venv\Scripts\python.exe' -m src.cli ...`。

**`CUDA out of memory`**
调小 `--batch-size`（16 → 8 → 4），或改用 `--device cpu`（会很慢）。

**GPU 利用率低（约 10%~30%）**
属正常现象：瓶颈在 CPU 解码。使用 [多进程分片](#42-多进程分片并发推荐) 可显著提升。

**特征维度不匹配**
`--kind` 与模型期望不一致。例如模型由 `embed_mert95_L6-12` 训练，推理时却取到单层缓存。检查模型包中的 `layers` 字段。

**`ConvergenceWarning: max_iter reached`**
LogisticRegression 在 5376 维上迭代不足。属已知问题，不影响可用性；提高 `max_iter` 或改用 `mlp` 可获得更优结果。

**个别曲目提取失败**
通常是损坏文件。日志会打印失败 `uid`，其余曲目不受影响；重新执行命令会自动跳过已完成部分。

**跨数据集迁移类别报错**
两套数据只有 `hiphop / pop / rock` 三类可对齐，迁移实验仅在这三类上进行。

**`predict` 找不到默认模型**
默认路径为 `runs/models/handcrafted_fma_svm.joblib`。先用 `--list-models` 查看实际存在的模型，再通过 `--model-path` 指定。

---

## 9. 实验结果

### 9.1 FMA medium（官方 test，2551 首）

| 配置 | 准确率 | 宏平均 F1 | Top-3 |
|---|---:|---:|---:|
| 单层 + LogReg（初版） | 0.6558 | 0.4230 | 0.8503 |
| 单层 + LogReg + class_weight | 0.6100 | 0.4311 | 0.8142 |
| 单层 + MLP | 0.6507 | 0.4156 | — |
| **多层 L6-12 + LogReg** | 0.6633 | **0.4836** | 0.8510 |
| **多层 L6-12 + MLP** | **0.6758** | 0.4677 | — |

### 9.2 GTZAN（分层 5 折）

| 配置 | 准确率 | 宏平均 F1 |
|---|---:|---:|
| 手工特征 + HGB | 0.8278 | 0.8269 |
| 单层 + LogReg（初版） | 0.8689 | 0.8683 |
| **多层 L6-12 + LogReg** | **0.9099** | **0.9095** |
| 多层 L6-12 + MLP | 0.8969 | 0.8961 |

### 9.3 跨数据集迁移（FMA → GTZAN，3 共有类）

| 特征 / 模型 | 准确率 | 宏平均 F1 |
|---|---:|---:|
| 手工特征 + SVM | 0.5900 | 0.5655 |
| 预训练表征 + LogReg | **0.6467** | **0.6312** |

**结论**：多层预训练表征是最大增益来源；准确率与宏平均 F1 必须同时看——FMA 长尾场景下二者相差约 18 个百分点，只看准确率会掩盖冷门类别失效。

---

## 10. 项目结构

```
Music Genre Recog/
├── configs/
│   └── default.yaml            全局配置
├── dataset/
│   └── scripts/                数据集下载与校验脚本
├── docs/
│   ├── figures/                统计图（类别分布、模型对比）
│   ├── midterm_report.md       期中汇报材料
│   └── rock_subgenre_analysis.md
├── models/
│   └── MERT-v1-95M/            本地模型权重（不入库，首次运行自动下载）
├── runs/                       所有产物（不入库）
│   ├── manifest.csv
│   ├── features/               特征缓存
│   ├── models/                 模型权重
│   └── reports/                评估指标与图表
├── src/
│   ├── cli.py                  统一命令行入口
│   ├── common/
│   │   ├── audio.py            音频加载与重采样
│   │   ├── cache.py            批量特征缓存
│   │   ├── config.py           配置解析
│   │   ├── features.py         手工声学特征
│   │   ├── manifest.py         清单构建
│   │   └── metrics.py          指标与聚合
│   └── ml/
│       ├── baseline.py         训练与评估
│       ├── embedding.py        MERT 表征提取
│       ├── predict.py          单曲推理
│       └── transfer.py         跨数据集迁移
└── README.md
```

---

## 11. 图像清单与来源

仓库共纳入 **17 张 PNG**：3 张文档配图 + 14 张实验结果图。所有图片均可由仓库内代码与数据重新生成；`runs/reports_small/` 下的早期对照图不入库，避免与主线结果混淆。

### 11.1 文档配图（`docs/figures/`）

| 文件 | 内容 | 数据来源 |
|---|---|---|
| `fma_class_distribution.png` | FMA medium 16 类曲目数分布（长尾） | `runs/manifest.csv` 按 `label` 聚合 |
| `gtzan_class_distribution.png` | GTZAN 10 类曲目数分布（均衡） | `runs/manifest.csv` 按 `label` 聚合 |
| `model_comparison.png` | 单层/多层 × LogReg/MLP 的准确率与宏 F1 对比 | `runs/reports/*.json` 汇总 |

> 这三张图的绘制脚本为临时统计脚本，未纳入仓库；数据源与聚合口径即上表所列，可按 [第 2 节](#2-数据准备) 重建清单后重绘。

### 11.2 实验结果图（`runs/reports/`）

**混淆矩阵**：由 `src/common/metrics.py` 的 `save_confusion()` 生成（按真实类别归一化，dpi=140），每次 `train-baseline` 训练结束自动写出。

| 文件 | 对应命令 |
|---|---|
| `confusion_fma_baseline_hgb.png` | `train-baseline --dataset fma --kind handcrafted --model hgb` |
| `confusion_fma_baseline_svm.png` | `train-baseline --dataset fma --kind handcrafted --model svm` |
| `confusion_fma_embed_mert95_logreg.png` | `train-baseline --dataset fma --kind embed_mert95 --model logreg` |
| `confusion_fma_embed_mert95_mlp.png` | `train-baseline --dataset fma --kind embed_mert95 --model mlp` |
| `confusion_fma_embed_mert95_L6-12_logreg.png` | `train-baseline --dataset fma --kind embed_mert95_L6-12 --model logreg` |
| `confusion_fma_embed_mert95_L6-12_mlp.png` | `train-baseline --dataset fma --kind embed_mert95_L6-12 --model mlp` |
| `confusion_gtzan_baseline_hgb.png` | `train-baseline --dataset gtzan --kind handcrafted --model hgb` |
| `confusion_gtzan_baseline_svm.png` | `train-baseline --dataset gtzan --kind handcrafted --model svm` |
| `confusion_gtzan_embed_mert95_logreg.png` | `train-baseline --dataset gtzan --kind embed_mert95 --model logreg` |
| `confusion_gtzan_embed_mert95_mlp.png` | `train-baseline --dataset gtzan --kind embed_mert95 --model mlp` |
| `confusion_gtzan_embed_mert95_L6-12_logreg.png` | `train-baseline --dataset gtzan --kind embed_mert95_L6-12 --model logreg` |
| `confusion_gtzan_embed_mert95_L6-12_mlp.png` | `train-baseline --dataset gtzan --kind embed_mert95_L6-12 --model mlp` |

> 文件名规则：`confusion_{dataset}_{prefix}_{model}.png`，其中 `prefix` 在手工特征路线下为 `baseline`，在 embedding 路线下为 `--kind` 的值。

**跨数据集迁移图**：由 `src/ml/transfer.py` 生成，仅含 `hiphop / pop / rock` 三个共有类。

| 文件 | 对应命令 |
|---|---|
| `transfer_handcrafted_svm_fma2gtzan.png` | `transfer --kind handcrafted --model svm --direction fma2gtzan` |
| `transfer_embed_mert95_logreg_fma2gtzan.png` | `transfer --kind embed_mert95 --model logreg --direction fma2gtzan` |
