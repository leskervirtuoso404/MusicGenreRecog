# 基于预训练音频表征的音乐流派自动识别系统

给一段音频，输出它最可能属于哪几个流派以及对应置信度。

系统提供两条可对照的技术路线：**手工声学特征 + 传统分类器**（CPU 可跑、可解释），以及 **MERT 预训练表征 + 轻量分类头**（精度更高、需 GPU）。全部流程通过命令行完成，训练与评估可复现。

| 基准 | 最佳配置 | 准确率 | 宏平均 F1 |
|---|---|---:|---:|
| FMA medium（16 类，长尾） | 多层 embedding + MLP | **0.6758** | 0.4677 |
| FMA medium（16 类，长尾） | 多层 embedding + LogReg | 0.6633 | **0.4836** |
| GTZAN（10 类，均衡） | 多层 embedding + LogReg | **0.9099** | **0.9095** |

> 相关文档：[期中汇报材料](docs/midterm_report.md) ｜ [摇滚细分领域分析](docs/rock_subgenre_analysis.md) ｜ [模型训练完整文档](docs/model_training.md) ｜ [predict v1 算法](docs/predict_v1_algorithm.md) ｜ [段落切分与 predict v2 算法](docs/segment_structure_and_predict_v2.md) ｜ [v1/v2 采样策略对比（13 首）](toBRecog/v1_vs_v2/report.md) ｜ [自建摇滚测试集 v1 评测](selfmade_testset_eval/rock_testset_eval/v1/report.md) ｜ [自建摇滚测试集 v1/v2 对比](selfmade_testset_eval/rock_testset_eval/v2/report.md)

---

## 目录

- [项目速览](#项目速览)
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
- [12. 术语表](#12-术语表)
- [13. 设计问题速答](#13-设计问题速答)

---

## 项目速览

一句话：把「听歌判流派」拆成 **统一解码 → 切 3 秒片段 → 提特征 → 训练分类头 → 曲目级融合** 五步。整个流程很像给歌曲做一次「体检」：

| 体检环节 | 项目里的对应步骤 |
|---|---|
| 抽血、量身高体重 | 把音频读进来，统一采样率/声道/时长 |
| 分段化验 | 把 30 秒切成 10 个 3 秒小段 |
| 出化验单（一堆数值指标） | 每片提取特征向量（102 维手工特征，或 768/5376 维 embedding） |
| 医生根据化验单判断 | 分类器输出该切片的流派概率 |
| 综合多张化验单下结论 | 10 个切片概率求平均，得到整曲结论 |

完整链路：

```
原始音频 song.mp3 / song.wav
  │ ① 统一解码：22050 Hz / 单声道 / 取前 30 秒（MERT 路线固定 24 kHz）
  │ ② 切片：30 s → 10 × 3 s（不重叠、不随机）
  ├── 路线 A（手工）：librosa 计算 51 项指标 → 每片 mean/std → 102 维
  └── 路线 C（预训练）：MERT-v1-95M 冻结 → 每片 768 维，或取 L6-12 拼接 5376 维
  │ ③ 分类头：HGB / SVC / LogReg / MLP
  │ ④ 曲目级聚合：切片概率按曲目取均值（保留置信度，抑制噪声片段）
  └── ⑤ 输出 Top-k 流派 + 概率
```

各阶段的 CLI 子命令：

| 子命令 | 作用 | 阶段 |
|---|---|---|
| `build-manifest` | 扫描两套数据集，生成统一清单 | 数据准备（一次性） |
| `cache-features` | 批量计算手工特征并落盘 | 路线 A 特征 |
| `cache-embeddings` | 批量计算 MERT 表征并落盘 | 路线 C 特征 |
| `train-baseline` | 训练 + 评估 | 建模 |
| `predict` / `predict-v2` | 单曲推理（v1 前 30 秒 / v2 结构感知多段采样） | 使用 |
| `transfer` | 跨数据集迁移实验 | 研究 |

> **为什么把特征缓存到文件？** 提特征慢（GPU 跑 2.5 万首要几十分钟），训练分类头只要几分钟。每次调参都重提特征会让迭代无法接受，所以特征存成 `runs/features/{kind}/{dataset}/{uid}.npy`，训练时直接读。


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

### 4.5 结构感知推理（v2，推荐用于全长歌曲）

`predict` 只看**前 30 秒**，遇到「前奏不等于全曲风格」的歌曲容易误判。`predict-v2` 复用同一个模型与同样的 3 秒切片，只改变**取片位置与聚合方式**：

1. 先做结构分析（`audio_toolkit/segment_structure.py`），得到段落边界与各段能量；
2. 取**高能量段**（15 s / 5 片 / 权重 0.45）、**中能量段**（12 s / 4 片 / 0.35）、**首段**（9 s / 3 片 / 0.20）；
3. 段内求均值 → 熵置信度修正（`c = clip(1 − H/log C, 0.7, 1)`）→ 权重归一化 → 加权融合；
4. 结构分析不可用（音频过短、有效段不足 2 个）时自动回退到 v1 的口径。

```bash
# 只看采样计划，不加载模型
python -m src.cli predict-v2 --audio "toBRecog/mp3/Radiohead - Fake Plastic Trees.mp3" --dry-run

# 完整推理
python -m src.cli predict-v2 \
  --audio "toBRecog/mp3/Radiohead - Fake Plastic Trees.mp3" \
  --model-path runs/models/embed_mert95_L6-12_fma_logreg.joblib \
  --topk 5 --json out.json
```

代价是单曲多花约 1.5–2 s（结构分析），收益见 9.4 / 9.5 节。批量评测时结构分析每首歌只做一次、多个模型共享（`predict_v2(..., structure=...)`），MERT 权重也做了进程级缓存，避免逐首重复加载。

### 4.6 跨数据集迁移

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

### `predict-v2`（结构感知多段采样）

| 参数 | 默认 | 说明 |
|---|---|---|
| `--audio` | — | 待识别音频路径（必填） |
| `--model-path` | `runs/models/handcrafted_fma_svm.joblib` | 模型文件，与 `predict` 共用同一批产物 |
| `--topk` | `3` | 输出前 k 个候选 |
| `--json` | — | 把采样计划与完整概率写入 JSON |
| `--dry-run` | 关闭 | 只输出采样计划，不加载模型 |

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
| `toBRecog/result/<歌曲>/` | 单曲 BPM/调式 `tempo_key.json`、段落 `structure.json` 与 `structure.png` |
| `toBRecog/v1_vs_v2/` | v1/v2 对比的逐曲 JSON、`per_song.csv`、`summary.json`、图表与报告 |
| `selfmade_testset_eval/rock_testset_eval/{v1,v2}/` | 自建摇滚测试集 100 首 × 7 模型的评测：逐曲 `raw/*.json`、长表、`summary.json`、图表与报告（v1/v2 目录结构一致） |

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

### 9.4 v1 / v2 采样策略对比（13 首全长歌曲）

固定模型与 3 秒切片，只改「取哪些切片 + 如何聚合」。参考标注为人工粗标（12 首可判），仅用于观察趋势，不是金标准：

| 指标 | MERT v1 | MERT v2 | 手工 v1 | 手工 v2 |
|---|---:|---:|---:|---:|
| Top-1 命中（/12） | 5 | **7** | 4 | **5** |
| Top-3 命中（/12） | 6 | **9** | 5 | **7** |
| Top-1 平均置信度 | 0.525 | **0.595** | 0.396 | 0.410 |
| 段间一致性 均值 | — | 0.798 | — | 0.628 |
| 单曲耗时 | 0.13 s | 1.91 s | 0.22 s | 1.80 s |

- 收益主要来自「前 30 秒只是前奏」的歌曲（如 Fake Plastic Trees 由 Folk 改为 Rock、Return To The Wild 由 Pop 改为 Electronic）。
- 反向案例：Beat It 被高能量段的吉他 riff 主导，Pop 被判成 Rock，说明纯能量选段有偏。
- 熵置信度修正在 8 类手工模型上因概率分布平坦而全部退化到下界 0.7，等于未启用。
- 逐曲过程记录、5 张对比图与完整结论见 [`toBRecog/v1_vs_v2/report.md`](toBRecog/v1_vs_v2/report.md)。

### 9.5 自建摇滚测试集（100 首）：v1 / v2 多层面对比

自建测试集 `D:\Desktop\program\ncmWS\genre_testset`（100 首、全部 Rock、英语，附 `testset_rock.csv` 元数据，100/100 匹配）。固定训练侧、只改推理口径，让 7 个已训练模型各跑一遍：

| 模型 | Top-1 v1 → v2 | Top-3 v1 → v2 |
|---|---:|---:|
| **FMA · MERT-L12** | 64% → **91%** | 83% → **99%** |
| FMA · 手工-HGB | 26% → 56% | 43% → 86% |
| FMA · 手工-SVM | 27% → 56% | 48% → 83% |
| FMA · MERT-L6-12 | 34% → 58% | 58% → 81% |
| GTZAN · MERT-L12 | 44% → 52% | 78% → 88% |
| GTZAN · 手工-SVM | 22% → 30% | 57% → 81% |
| GTZAN · 手工-HGB | 12% → 6% | 40% → 53% |

- **v2 直接命中 v1 的失败模式**：v1 中被 7 个模型全判错的 25 首，v2 有 19 首被至少一个模型救回；最佳模型是 28 首「错→对」对 1 首「对→错」的单向改善。
- 唯一退化的 GTZAN 手工-HGB 揭示了类别体系问题：它的 Rock/Metal 边界靠响度，采到高能量段反而把 50 首推向 Metal。推理口径的收益需要匹配的分类粒度。
- **计时**（RTX 4070 Laptop）：v1 全量 53.7 s、单首 0.535 s（7 模型 + 3 种特征）；v2 全量 592 s、单首 5.918 s（其中结构分析固定 1.91 s）。线上单模型口径 v1 约 0.14–0.21 s/首、v2 约 2.42–2.58 s/首，即 **11–19 倍延迟换 +27 pt 准确率**。
- 单类测试集只能测 Rock 召回（= Top-1 判为 Rock 的比例），precision / 宏 F1 无定义；两份报告均在局限一节声明了这点。
- 复现（先 v1、再 v2，v2 的对比要读 v1 结果）：

```bash
python selfmade_testset_eval/rock_testset_eval/v1/run_eval.py
python selfmade_testset_eval/rock_testset_eval/v2/run_eval_v2.py
```

- 逐曲结果、13 张图与分层面分析：[`v1/report.md`](selfmade_testset_eval/rock_testset_eval/v1/report.md)、[`v2/report.md`](selfmade_testset_eval/rock_testset_eval/v2/report.md)。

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
│   ├── rock_subgenre_analysis.md
│   ├── model_training.md                  模型训练完整文档
│   ├── predict_v1_algorithm.md             predict v1 推理算法
│   └── segment_structure_and_predict_v2.md 段落切分 + predict v2 算法
├── audio_toolkit/              音频分析工具（独立于分类主线，可单独使用）
│   ├── normalize_audio.py      响度归一化
│   ├── detect_tempo_key.py     BPM 与调式检测
│   ├── segment_structure.py    结构/段落切分
│   └── docs/                   工具说明与 13 首测试报告
├── toBRecog/                   全长歌曲落地验证
│   ├── mp3/                    13 首测试音频
│   ├── result/                 每首歌的 BPM/调式/结构结果与图
│   └── v1_vs_v2/               v1/v2 采样策略对比（脚本、逐曲记录、图表、报告）
├── selfmade_testset_eval/     自建测试集评测（v1 / v2 目录结构一致）
│   └── rock_testset_eval/
│       ├── v1/                 前 30 秒等权平均：脚本、指标、7 张图、报告
│       └── v2/                 结构加权采样：脚本、指标、6 张图、对比报告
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
│       ├── predict.py          单曲推理（v1：前 30 秒）
│       ├── predict_v2.py       结构感知多段采样推理（v2）
│       └── transfer.py         跨数据集迁移
└── README.md
```

---

## 11. 图像清单与来源

仓库共纳入 **51 张 PNG**：3 张文档配图 + 14 张实验结果图 + 2 张音频工具配图 + 14 张单曲结构图 + 5 张 v1/v2 对比图 + 7 张自建测试集 v1 图 + 6 张自建测试集 v2 图。所有图片均可由仓库内代码与数据重新生成；`runs/reports_small/` 下的早期对照图不入库，避免与主线结果混淆。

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

### 11.3 音频工具配图（`audio_toolkit/docs/figures/`）

| 文件 | 内容 | 生成方式 |
|---|---|---|
| `structure_beat_it.png` | Michael Jackson《Beat It》段落切分与聚类可视化 | `segment_structure.py` |
| `structure_caodong.png` | 草东没有派对《空》段落切分与聚类可视化 | `segment_structure.py` |

### 11.4 单曲结构图（`toBRecog/result/<歌曲>/`）

`toBRecog/` 下 13 首全长歌曲各一张 `structure.png`（共 13 张），另加 `Radiohead - Fake Plastic Trees` 的合并版本 `structure_merge.png`（1 张），共 **14 张**。由 `audio_toolkit/segment_structure.py` 生成，同目录的 `structure.json` / `tempo_key.json` 保存对应数值结果。

### 11.5 v1/v2 对比图（`toBRecog/v1_vs_v2/figures/`）

5 张图统一由 `toBRecog/v1_vs_v2/run_compare.py` 生成（`--figures-only` 可只重画）：

| 文件 | 内容 |
|---|---|
| `f01_agreement.png` | 每首歌 v2 三段投票的加权一致性 |
| `f02_confidence.png` | v1 vs v2 的 Top-1 概率对比 |
| `f03_slices.png` | v2 每首歌的高/中/首段切片构成 |
| `f04_timing.png` | v1 vs v2 单曲推理耗时 |
| `f05_label_change.png` | 两条路线 Top-1 标签变更计数 |

### 11.6 自建测试集评测图（`selfmade_testset_eval/rock_testset_eval/`）

v1 的 7 张由 `v1/run_eval.py` 生成（`--figures-only` 只重画）：

| 文件 | 内容 |
|---|---|
| `f01_accuracy.png` | 7 个模型的 Top-1 / Top-3 准确率 |
| `f02_pred_distribution.png` | 各模型 Top-1 预测分布（误判去向） |
| `f03_p_rock_box.png` | 各模型 P(Rock) 分布箱线图 |
| `f04_hit_heatmap.png` | 100 首 × 7 模型命中热力图 |
| `f05_conf_vs_acc.png` | 置信度与准确率的关系 |
| `f06_model_agreement.png` | 跨模型预测一致性 |
| `f07_timing.png` | 单首端到端耗时分布与各模型打分耗时 |

v2 的 6 张由 `v2/run_eval_v2.py` 生成：

| 文件 | 内容 |
|---|---|
| `f01_v1_vs_v2_accuracy.png` | 逐模型 v1/v2 准确率双柱与差值 |
| `f02_label_flips.png` | v1 错→v2 对 / v1 对→v2 错 的双向翻转 |
| `f03_p_rock_shift.png` | 逐曲 P(Rock) 从 v1 到 v2 的迁移散点 |
| `f04_timing.png` | v2 在线耗时分布与 v1 单首基准线 |
| `f05_sampling_behaviour.png` | 切片数分布与段间一致性 |
| `f06_confidence_shift.png` | P(Rock) 与 Top-1 置信度的双栏对照 |

---

## 12. 术语表

### 12.1 音频与 MIR

| 名词 | 解释 |
|---|---|
| 采样率 (Sample Rate) | 每秒记录多少个采样点。本项目手工路线 22050 Hz，MERT 路线 24000 Hz |
| 单声道 (Mono) | 只有一路信号。流派识别不需要空间信息，还能省一半数据量 |
| 切片 / 片段 (Segment) | 从长音频中截出的一小段，本项目为 3 秒 |
| 帧 (Frame) | 频谱分析的最小时间窗口，本项目 hop=512（约 23 ms） |
| MFCC | 梅尔频率倒谱系数，模拟人耳非线性感知，音频领域最经典的特征 |
| 频谱质心 / 带宽 / 滚降 / 平坦度 | 描述音色亮度、频谱宽度、能量集中度、噪声程度的统计量 |
| 过零率 (ZCR) | 波形穿过零轴的频率，打击乐、嘶嘶声偏高 |
| RMS | 均方根能量，衡量响度；v2 用 `rms_db` 判断段落能量高低 |
| Chroma / Tonnetz | 12 音级能量分布 / 和声关系的几何表示 |
| BPM / Tempo | 每分钟节拍数 |
| Onset | 音符或打击的起始时刻，是节拍检测的基础 |
| MIR | Music Information Retrieval，音乐信息检索，本课题所属学科 |

### 12.2 深度学习与表征

| 名词 | 解释 |
|---|---|
| 预训练 (Pre-training) | 先在大规模数据上训练通用模型，再用于下游任务 |
| 自监督学习 (Self-supervised) | 不用人工标签，用数据自身构造监督信号；MERT 即如此训练 |
| 表征 / Embedding | 把复杂输入压缩成定长向量，向量中隐含语义 |
| Backbone | 负责提特征的主体网络，本项目为 MERT |
| Transformer | 基于自注意力的网络架构，擅长处理序列 |
| 层 / Hidden State | Transformer 由多层堆叠，不同层捕获不同抽象级别 |
| 冻结 (Freeze) | 训练时不更新该部分参数 |
| 微调 (Fine-tuning) | 用目标任务数据继续训练预训练模型；本项目**没有**做 |
| 线性探针 (Linear Probing) | 冻结 backbone，只在其输出上训练线性分类器，用于评估表征质量 |
| Forward Hook | PyTorch 机制，可拦截某一层的输入输出；本项目用它取 MERT 中间层 |
| 批处理 (Batch) | 一次同时处理多个样本，提升硬件利用率 |

### 12.3 分类与评估

| 名词 | 解释 |
|---|---|
| 多类别单标签分类 | 每个样本只属于 N 类中的 1 个 |
| Softmax / Logits | 把未归一化分数转成概率分布 / 转之前的原始分数 |
| Argmax / Top-k | 取概率最大类 / 输出概率最高的前 k 个候选 |
| 过拟合 (Overfitting) | 训练集表现好、新数据上差 |
| Early Stopping | 验证集指标不再提升就停止训练 |
| class_weight / sample_weight | 类别级 / 样本级权重，让稀有类的错误罚得更重 |
| 准确率 (Accuracy) | 判对比例 |
| 精确率 / 召回率 / F1 | 不冤枉 / 不漏掉 / 二者的调和平均 |
| 宏平均 (Macro) | 每类单独算指标再等权平均，稀有类与大类同权 |
| 混淆矩阵 | N×N 表格，看「A 被误判成 B」的分布 |
| 支持度 (Support) | 某类在测试集中的真实样本数 |

### 12.4 数据与工程

| 名词 | 解释 |
|---|---|
| 长尾分布 (Long-tail) | 极端类别不平衡；本项目 FMA 头尾比 338:1 |
| 数据泄漏 (Data Leakage) | 测试信息混入训练；本项目按**曲目级**划分，避免同曲切片跨集 |
| 分层采样 (Stratified) | 划分数据时保持各类比例一致 |
| 多示例学习 (Multi-Instance) | 一个「包」（曲目）含多个「实例」（切片），标签在包级别 |
| 测试时增强 (TTA) | 推理时对多个变换版本分别预测再融合 |
| 域偏移 (Domain Shift) | 训练与测试分布不同（FMA → GTZAN 即存在） |
| 分片 (Sharding) | 把数据按规则切成 N 份，多进程并行处理 |
| GPU 利用率 | GPU 实际忙碌的时间占比；低说明在等 CPU 解码 |
| 断点续跑 | 中断后从已完成处继续；本项目按 `uid` 判断文件是否已存在 |

---

## 13. 设计问题速答

| 问题 | 回答 |
|---|---|
| 为什么不做端到端微调？ | 数据量与算力都不够（2.5 万首微调 9500 万参数易过拟合），且会污染「特征好坏」这一对比结论 |
| 为什么切片而不是整曲输入？ | 数据量放大 10 倍、可抑制局部噪声、算力可控 |
| 为什么手工特征和 embedding 都做？ | 需要对照组才能证明预训练表征的增益（GTZAN +4.1 pt、FMA +4.5 pt） |
| 为什么用两套数据集？ | GTZAN 验证**上限**（均衡），FMA 暴露**真实长尾难度** |
| 为什么缓存特征？ | 提特征慢、训练快，分离后调参迭代效率高 |
| 为什么同时看准确率和宏 F1？ | 长尾场景下准确率会掩盖尾部失效（FMA 上二者相差 18 pt） |
| 3 秒切片会不会太短？ | 3 秒约覆盖 1–2 小节，是音色与节奏信息量的折中；手工特征本身不含节奏项，加长切片收益有限 |
| v2 为什么不改训练侧？ | 训练素材只有 30 秒且无明显段落，改训练侧会破坏既有模型与结论；v2 的收益来自推理端信息利用 |
| v2 多花 11–19 倍延迟值得吗？ | 在自建 100 首摇滚集上换来 +27 pt Top-1（64% → 91%）与 Top-3 99%，且只需一次结构分析；若追求低延迟可保留 v1，或按 [v2 报告](selfmade_testset_eval/rock_testset_eval/v2/report.md) 5.3 节的思路只解码需要的三个窗口，把 2.4 s 压到 1 s 内 |
