# 模型训练完整文档

> 对应实现：[`src/ml/baseline.py`](../src/ml/baseline.py)（训练/评估/落盘）、[`src/ml/embedding.py`](../src/ml/embedding.py)（预训练表征）、[`src/common/cache.py`](../src/common/cache.py)（手工特征缓存）、[`src/common/manifest.py`](../src/common/manifest.py)（统一清单）、[`src/common/metrics.py`](../src/common/metrics.py)（聚合与指标）
>
> 上下游文档：[predict v1 推理算法](predict_v1_algorithm.md) ｜ [段落切分与 predict v2 算法](segment_structure_and_predict_v2.md) ｜ [项目 README](../README.md)
>
> 本文只讲**训练侧**。推理侧怎么取切片、怎么加权融合，见上面两篇算法文档。

---

## 摘要

本项目的「训练」有两条路线，共用同一套训练协议：

| 路线 | 特征 | 分类头 | 典型耗时 |
|---|---|---|---|
| A（手工特征） | librosa 51 项帧级指标 → 每 3 秒切片 mean/std → **102 维** | SVM（RBF）/ HGB | CPU 可跑，特征提取是瓶颈 |
| C（预训练表征） | MERT-v1-95M 冻结 → 每片 **768 维**；取第 6–12 层拼接为 **5376 维** | LogReg / MLP | 需 GPU 提特征，训练本身很快 |

四个关键约定，先记住再往下读：

1. **不微调 backbone**。MERT 全程 `eval()` + `torch.no_grad()`，只训练「特征 → 流派」这一层浅分类器（线性探针思路）。
2. **切片级训练、曲目级评估**。10 个 3 秒切片各自是一个样本；评估时把同一首歌的切片得分求平均，再 argmax。
3. **特征先缓存成 `.npy`，训练只读缓存**。提特征慢（GPU 2.5 万首要几十分钟），训练分类头是分钟级；两者解耦后调参不必重提特征。
4. **划分以「曲目」为单位**。同一首歌的所有切片只会出现在同一个 split 里，不存在切片级泄漏。

最终结果（详细表见第 5 节）：

| 基准 | 最佳配置 | 准确率 | 宏平均 F1 |
|---|---|---:|---:|
| FMA medium（16 类，长尾） | 多层 embedding + MLP | **0.6758** | 0.4677 |
| FMA medium（16 类，长尾） | 多层 embedding + LogReg | 0.6633 | **0.4836** |
| GTZAN（10 类，均衡） | 多层 embedding + LogReg | **0.9099** | **0.9095** |
| FMA → GTZAN 迁移（3 共有类） | 单层 embedding + LogReg | **0.6467** | **0.6312** |

---

## 一、训练全景

```text
build-manifest                      cache-features / cache-embeddings
  扫描两套数据集                        逐首解码 → 切 3 秒 → 提特征
  探测可解码性                          ↓
  FMA 用官方 split                  runs/features/{kind}/{dataset}/{uid}.npy
  GTZAN 做分层 5 折                      （按 uid 命名，可断点续跑）
        ↓                                    ↓
   runs/manifest.csv  ────────────→  load_features()：读回全部 npy，拼成
                                      X (n_segment, dim) + 同序 meta
                                             ↓
                                     train-baseline
                                     ├── FMA：train 拟合 → validation 记录
                                     │         → train+val 重训 → test 报告
                                     └── GTZAN：5 折逐折训练/评估 → 汇总
                                             ↓
                        runs/reports/*.json + confusion_*.png + *_summary.md
                                             ↓
                        fit_and_save()：全体数据重训 → runs/models/*.joblib
                                             ↓
                              predict / predict-v2 加载 bundle 推理
```

对应子命令：

| 子命令 | 作用 | 是否必需 |
|---|---|---|
| `build-manifest` | 生成统一清单 | 一次性 |
| `cache-features` | 路线 A 手工特征落盘 | 路线 A 必需 |
| `cache-embeddings` | 路线 C 预训练表征落盘 | 路线 C 必需 |
| `train-baseline` | 训练 + 评估 + 保存部署模型 | 必需 |
| `transfer` | 跨数据集迁移（3 共有类） | 可选实验 |

---

## 二、训练数据

### 2.1 两套数据集

| 项 | FMA medium | GTZAN |
|---|---|---|
| 清单行数 | 25 000 | 1 000 |
| 可解码 | 24 791（209 首损坏） | 999（1 首损坏） |
| 类别数 | 16 | 10（每类 100 首，完全均衡） |
| 划分 | 官方 `training / validation / test` | 分层 5 折 `fold0..fold4` |
| 划分数 | 19 922 / 2 505 / 2 573 | 约 200 首/折 |
| 音频 | mp3（44.1 kHz 立体声，约 30 s 片段） | wav（22.05 kHz 单声道，30 s） |

两套数据一共 26 000 行，其中 **210 行不可解码（0.81%）**，在清单阶段被标记 `readable=False`，后续特征提取与训练全部跳过。处理方式是「跳过 + 记录」，不中断整体流程。

### 2.2 统一清单

`build-manifest` 把结构完全不同的两套数据收敛成同一张表，后续所有环节只读这张表。

| 列 | 含义 |
|---|---|
| `uid` | 全局唯一 id，形如 `fma_000002` / `gtzan_rock_00012`；特征文件名就是它 |
| `dataset` | `fma_medium` / `gtzan` |
| `path` | 相对项目根的路径 |
| `label` | 原始标签（FMA 取 `track.genre_top`，GTZAN 取目录名） |
| `label_norm` | 跨数据集归一化标签，只有 `hiphop / pop / rock` 三类非空 |
| `split` | FMA：`training/validation/test`；GTZAN：`fold0..fold4` |
| `source_id` | 原始标识（FMA track_id / GTZAN 文件名主干） |
| `duration` | 时长（秒），`soundfile.info` 只读文件头 |
| `readable` | 能否正常打开 |

划分细节：

- **FMA**：直接采用官方 split。`small` 子集（8 000）与 `medium` 子集（17 000）互不重叠，合并为 25 000 首后仍沿用各自官方划分，**没有重新划分**。
- **GTZAN**：官方不给划分，用 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`，且**只在可解码样本上折**，避免坏文件让某折少样本。折标签写回 `split` 列。

### 2.3 类别分布与长尾

FMA medium（16 类，长尾比 **338 : 1**）：

| 类别 | 曲目数 | 类别 | 曲目数 |
|---|---:|---|---:|
| Rock | 7 103 | Classical | 619 |
| Electronic | 6 314 | Old-Time / Historic | 510 |
| Experimental | 2 251 | Jazz | 384 |
| Hip-Hop | 2 201 | Country | 178 |
| Folk | 1 519 | Soul-RnB | 154 |
| Instrumental | 1 350 | Spoken | 118 |
| Pop | 1 186 | Blues | 74 |
| International | 1 018 | Easy Listening | 21 |

这个分布直接决定了两件事：

1. **准确率会被大类主导**。模型把所有曲子押 Rock/Electronic 也能拿到不低的准确率。
2. **宏平均 F1 才是真实水平**。test 集里 Blues 只有 8 首、Easy Listening 6 首（见 `embed_mert95_L6-12_fma_mlp.json`），这两类的 F1 基本是 0，直接把宏 F1 拉低约 18 个百分点。

GTZAN 10 类每类约 100 首，不存在长尾，所以 GTZAN 的准确率与宏 F1 几乎相等（0.9099 vs 0.9095）。

### 2.4 防泄漏的三条措施

| 措施 | 实现 |
|---|---|
| 曲目级划分 | `split` 是清单列，同一 `uid` 的全部切片共享一个 split |
| 标准化器只在训练切片上 fit | `make_pipeline(StandardScaler(), ...)`，`fit` 时只见到训练数据 |
| 迁移实验不混练 | `transfer` 只在一个数据集上 fit，另一个数据集仅前向评估 |

已知的**未解决**泄漏：GTZAN 不提供艺术家信息，同一艺术家的多首曲目可能被分到不同折，指标偏乐观。所有 GTZAN 结果 JSON 的 `_note` 字段与汇总表都写明了这一点。

---

## 三、特征层

两条路线的特征都是「每首 30 秒 → 10 个 3 秒切片 → 每片一个定长向量」，只是提取方式不同。

### 3.1 路线 A：手工特征（102 维）

实现在 [`features.py`](../src/common/features.py)，思路是**先在整首歌上算一遍帧级特征，再按切片聚合**——只做一次 STFT，比「先切音频再逐片算」快数倍，且均值可交换、结果等价。

帧级 51 维构成：

| 块 | 维度 | 说明 |
|---|---:|---|
| MFCC | 20 | 音色包络，`n_mfcc=20` |
| 谱质心 / 带宽 / 滚降 / 平坦度 | 4 | 亮度与噪声性 |
| 谱对比度 | 7 | 峰谷能量差，区分谐波/打击 |
| 过零率 | 1 | 高频噪声性 |
| RMS | 1 | 响度 |
| Chroma | 12 | 音高类分布 |
| Tonnetz | 6 | 调性关系 |
| **合计** | **51** | |

切片聚合：

```text
per_seg = round(segment_seconds × sr / hop) = round(3 × 22050 / 512) = 129 帧
n_seg   = floor(n_frames / per_seg)
X_i     = [ mean(frames_i) , std(frames_i) ]   → 51 + 51 = 102 维
```

`n_frames` 由 `center=True` 的 STFT 决定：30 秒 × 22 050 = 661 500 采样 → 1 292 帧；`1292 / 129 = 10.0` → 10 个切片，最后 2 帧丢弃。若歌曲只有 29.98 秒，帧数仍可能凑出第 10 片（帧级补齐），这是与路线 C 的一个细微差别，见 3.4。

缓存：`runs/features/handcrafted/{dataset}/{uid}.npy`，形状 `(10, 102)`，float32，**每首 4 KB**。全量 25 785 个文件共 **103.5 MB**。

### 3.2 路线 C：预训练表征（768 / 5376 维）

实现在 [`embedding.py`](../src/ml/embedding.py)。backbone 注册表：

| 名称 | HuggingFace 仓库 | 采样率 | 隐层维度 | 备注 |
|---|---|---:|---:|---|
| `mert95` | `m-a-p/MERT-v1-95M` | 24 000 | 768 | 本项目主力，12 层 |
| `mert330` | `m-a-p/MERT-v1-330M` | 24 000 | 1 024 | 更大，未跑全量 |
| `ast` | `MIT/ast-finetuned-audioset-...` | 16 000 | 768 | AudioSet 监督预训练 |

取特征方式：

```text
切片：波形上按 3 秒切，24000 × 3 = 72000 采样/片，不足一片的尾部丢弃
前向：torch.no_grad() + model.eval()（冻结，不更新任何参数）
池化：last_hidden_state.mean(dim=1)  → 时间维平均，得到 (768,)
```

`--layers` 控制多层融合，取值直接决定缓存目录名与特征维度：

| `--layers` | 含义 | 维度 | 缓存目录 |
|---|---|---:|---|
| `last`（默认） | 只取最后一层（第 12 层） | 768 | `embed_mert95` |
| `mean` | 第 1–12 层各自时序均值再平均 | 768 | `embed_mert95_Lmean` |
| `6-12` | 取第 6–12 层，各层时序均值**拼接** | 7 × 768 = **5 376** | `embed_mert95_L6-12` |
| `6,9,12` | 设计上为指定层号拼接 | 3 × 768 = 2 304 | `embed_mert95_L6-9-12`（**当前不可用**，见下） |

> 逗号写法有已知缺陷：`kind_of()` 会把逗号统一替换成连字符，得到 `embed_mert95_L6-9-12`；`parse_kind()` 回读时再把它当区间解析，"9-12" 就会抛 `ValueError`。因此**只支持 `last` / `mean` / 单个连续区间**（如 `6-12`、`1-6`）。需要非连续层组合时，应先修 `kind_of` 的分隔符。

多层实现用 `register_forward_hook` 直接抓 encoder 各层输出，而不是依赖 `output_hidden_states`——transformers 5.x 下的 MERT 即使传了该参数也拿不到 hidden_states，hook 更稳。

缓存：`runs/features/{kind}/{dataset}/{uid}.npy`，实测体积：

| kind | 单首形状 | 单首大小 | 全量（25 785 首） |
|---|---|---:|---:|
| `handcrafted` | (10, 102) | 4 KB | 103.5 MB |
| `embed_mert95` | (10, 768) | 30 KB | 716.3 MB |
| `embed_mert95_L6-12` | (10, 5 376) | 210 KB | 4 995.4 MB |

> 训练时 `load_features` 会把整表 `np.concatenate` 进内存。5376 维 × 约 23 万训练切片 × 4 字节 ≈ **4.5 GB**，这是跑 L6-12 的显存/内存下限；102 维同规模只有约 85 MB。

### 3.3 缓存机制

| 机制 | 说明 |
|---|---|
| 按 uid 命名 | `runs/features/{kind}/{dataset}/{uid}.npy`，与清单一一对应 |
| 断点续跑 | 目标文件已存在则直接跳过，中断后重跑不会重算 |
| 失败不中断 | 解码失败/过短写入 `_failed.csv`，其余继续 |
| 多进程（手工） | `ProcessPoolExecutor`，默认 `CPU 核数 − 1` |
| 分片并发（GPU） | `--shard-index i --num-shards n` 按行号取模拆分，多进程错峰「一个解码、一个跑 GPU」 |
| 进程级模型缓存 | 推理/评测时 `_EMBEDDER_CACHE` 复用已加载的 MERT 权重，避免逐首重启 |

### 3.4 两条路线的切片口径差异

| | 路线 A | 路线 C |
|---|---|---|
| 切片对象 | STFT **帧序列**（129 帧/片） | **波形**（72 000 采样/片） |
| 尾部余量 | 帧级补齐，可能凑满最后一片 | 不足 3 秒直接丢弃 |
| 实测例子 | `fma_000002`（29.98 s）→ 10 片 | 同一首 → 9 片 |

差异来自「帧数 × 512/22050 = 29.93 s」与「9 × 3 = 27 s」的取整不同。两条路线各自内部一致，不影响训练与评估的正确性，但不能拿 A 的切片数去核对 C 的。

---

## 四、分类头与超参

### 4.1 四个模型

全部实现在 [`baseline.py`](../src/ml/baseline.py) 的 `make_model()`，`seed` 取自 `configs/default.yaml` 的 `seed: 42`。

| 模型 | 参数 | 取值 | 备注 |
|---|---|---|---|
| `svm` | `StandardScaler` + `SVC` | `kernel=rbf, C=10.0, gamma=scale, cache_size=1024, class_weight=balanced` | 102 维手工特征的主力；无 `predict_proba` |
| `hgb` | `HistGradientBoostingClassifier` | `max_iter=400, learning_rate=0.1, max_leaf_nodes=31, early_stopping=False` | 树模型，不缩放；用样本权重平衡 |
| `logreg` | `StandardScaler` + `LogisticRegression` | `max_iter=1000, C=1.0, class_weight=balanced` | 路线 C 的线性探针，768/5376 维上表现最稳 |
| `mlp` | `StandardScaler` + `MLPClassifier` | `hidden=(512,256), relu, alpha=1e-4, batch=512, lr=1e-3, early_stopping=True, n_iter_no_change=10, max_iter=200` | 非线性头，GTZAN 上略逊于 LogReg |

`--model both` 的含义随路线变化：

| `--kind` | `--model both` 展开 |
|---|---|
| `handcrafted` | `svm` + `hgb` |
| `embed_*` | `logreg` + `mlp` |

### 4.2 类别不平衡处理

| 模型 | 方式 | 代码位置 |
|---|---|---|
| `svm` / `logreg` | `class_weight="balanced"`（sklearn 内部按频率倒数加权） | `make_model` |
| `hgb` | 显式传 `sample_weight` | `balanced_sample_weight()` + `fit_model()` |
| `mlp` | **不做任何加权** | — |

`balanced_sample_weight` 的权重：

```text
w_i = N / (C · count(y_i))
```

`mlp` 没做平衡是一个已知取舍：`MLPClassifier` 本身不接收 `class_weight`，改动需要重采样或自定义损失，当前阶段保持原样。后果是 FMA 长尾上 MLP 更倾向大类——它的准确率最高（0.6758）、宏 F1 却低于 LogReg（0.4677 vs 0.4836），正是这个机制的体现。

### 4.3 预处理

- `StandardScaler` 包在 `Pipeline` 里，与分类器一起 `fit`，推理时自动复用同一组均值/方差，不会出现「训练标准化了、推理忘了」的错误。
- `HGB` 不做标准化：树模型对单调变换不敏感，且 5376 维上 `StandardScaler` 只是徒增内存。
- 标签用 `LabelEncoder().fit(np.unique(y))`，类别顺序按字典序固定，并存进 bundle 的 `labels`，这是推理时概率下标与类别名对齐的唯一依据。

### 4.4 可复现性

| 环节 | 控制方式 |
|---|---|
| 数据划分 | FMA 用官方 split；GTZAN `random_state=42` |
| 模型随机性 | `random_state=cfg.seed`（HGB / MLP）；SVM 与 LogReg 确定性 |
| 特征 | 纯计算，无随机；`soxr` 重采样确定性 |
| 部署 | 同一份清单 + 同一份缓存 + 同一 seed → 同一模型 |

唯一不完全可控的是线程调度导致的浮点累加顺序差异，影响在 1e-6 量级，不改变结论。

---

## 五、训练协议

### 5.1 FMA：验证集记录 + train+val 重训

```python
X, meta = load_features(cfg, df[df.dataset == "fma_medium"], kind)
le = LabelEncoder().fit(meta["label"])
y  = le.transform(meta["label"])
tr, va, te = (meta["split"] == "training"), (meta["split"] == "validation"), (meta["split"] == "test")

# ① 只在 training 上拟合，用 validation 观察泛化（记录下来对比）
model = make_model(name, seed); fit_model(model, X[tr], y[tr])
acc_va = 曲目级准确率(model, X[va])

# ② 用 training + validation 从头重训，报告 test
model = make_model(name, seed); fit_model(model, X[tr | va], y[tr | va])
report = evaluate(曲目级预测(model, X[te]))
```

要点：

- **① 的模型只用于观察**。代码里没有网格搜索或自动选参，`validation_accuracy` 只是写进 JSON 供人工比较不同配置。
- **② 的模型才是报告对象**。FMA 官方 test 集从头到尾只参与评估，不参与拟合。
- 两次都是 `make_model()` 新建实例，不复用已拟合的模型，避免在验证集上拟合过的参数流入最终模型。

实测规模（`embed_mert95_L6-12`，16 类）：

| 项 | 值 |
|---|---:|
| 训练切片（training + validation） | 209 363 |
| test 切片 | 24 087 |
| test 曲目 | 2 551 |
| validation 曲目级准确率（L6-12 + LogReg） | 0.6948 |
| test 曲目级准确率 | 0.6633 |

validation 比 test 高约 3 个百分点，是「多见过 2 505 首验证集」的正常代价。

### 5.2 GTZAN：分层 5 折

```python
for k in range(5):
    test_mask  = (split == f"fold{k}")
    train_mask = ~test_mask
    model = make_model(name, seed); fit_model(model, X[train_mask], y[train_mask])
    fold_results.append(evaluate(曲目级预测(model, X[test_mask])))
pooled = evaluate(所有折的预测拼接)   # 汇总混淆矩阵用
```

报告三种数字：

| 指标 | 含义 |
|---|---|
| `folds[]` | 每折的完整指标 |
| `accuracy_mean` / `accuracy_std` | 5 折均值与标准差 |
| `macro_f1_mean` / `macro_f1_std` | 同上 |
| `pooled` | 5 折预测拼在一起算的混淆矩阵与指标 |

每折约 200 首测试（≈ 2 000 切片）、800 首训练（≈ 8 000 切片）。GTZAN 没有验证集，因此**不存在「重训」这一步**，每折模型即为该折的最终模型。

### 5.3 切片级打分 → 曲目级聚合

训练在切片上，评估在曲目上，中间这一步是两个基准、两条路线共用的：

```text
s_t = scores_of(model, x_t)                     t = 1..T（同一首歌的切片）
S(c) = (1 / T) · Σ_{t=1..T} s_t(c)              c = 1..C
ŷ = argmax_c S(c)
```

`scores_of()` 统一把模型输出整理成 `(n_sample, n_classes)`：

- 有 `predict_proba` → 直接用（HGB / LogReg / MLP）；
- 没有（SVC）→ `softmax(decision_function(X))`，**这不是校准概率**，只是把间隔压成可平均的正数；
- 模型只见过部分类别时，把列按 `classes_` 回填到完整类别空间，缺的类填 0。

聚合实现在 [`metrics.py`](../src/common/metrics.py) 的 `aggregate_by_track()`：`pd.factorize` 给 uid 编号，`np.add.at` 累加，再除以计数。

### 5.4 完整命令

```bash
# 1) 清单（一次性）
python -m src.cli build-manifest

# 2A) 路线 A 特征：CPU 多进程
python -m src.cli cache-features --kind handcrafted --jobs 8

# 2C) 路线 C 特征：单层 / 多层（多进程分片见 README 4.2）
python -m src.cli cache-embeddings --backbone mert95 --device cuda:0
python -m src.cli cache-embeddings --backbone mert95 --layers 6-12 --device cuda:0 --shard-index 0 --num-shards 3

# 3) 训练 + 评估（两个数据集、两个模型）
python -m src.cli train-baseline --kind handcrafted --dataset both --model both
python -m src.cli train-baseline --kind embed_mert95_L6-12 --dataset both --model both

# 4) 只评估不落盘（省掉部署模型的训练时间）
python -m src.cli train-baseline --kind embed_mert95_L6-12 --dataset gtzan --model logreg --no-save-model
```

### 5.5 训练耗时

训练阶段**不解码音频、不跑 GPU**，只是读 `.npy` 拼成矩阵后拟合分类器：

| 环节 | 量级 |
|---|---|
| 读取 20 万切片 × 102 维（约 85 MB） | 秒级 |
| 读取 20 万切片 × 5 376 维（约 4.5 GB） | 数十秒，主要受磁盘与内存带宽限制 |
| 手工特征 SVC（RBF，7 万切片 / 102 维） | 分钟级；`cache_size=1024`（MB）决定核矩阵缓存 |
| 手工特征 HGB（400 轮） | 分钟级 |
| embedding LogReg / MLP（20 万切片 / 768 或 5 376 维） | 数分钟至数十分钟 |
| 混淆矩阵 + JSON 写出 | 秒级 |

> 上表未逐项测时，只给量级。RBF-SVC 的训练复杂度随样本量超线性增长，20 万切片会明显变慢——这也是 embedding 路线默认配 `logreg/mlp` 而不是 `svm` 的原因之一。

真正的成本在特征提取：GPU 跑 2.5 万首 MERT 需要几十分钟（且单进程时 GPU 大量空转，所以推荐多进程分片）。这就是必须做特征缓存的原因。

---

## 六、评估与产物

### 6.1 指标

`evaluate()` 输出：

| 字段 | 含义 |
|---|---|
| `n_tracks` / `n_classes` | 评估曲目数与类别数 |
| `accuracy` | 曲目级 Top-1 准确率 |
| `macro_f1` | 各类 F1 的算术平均（长尾数据上更可信） |
| `per_class.{c}.precision/recall/f1/support` | 逐类指标，`support` 是该类测试曲目数 |
| `top3_accuracy` | 曲目级 Top-3 命中率（`top_k_accuracy_score`） |
| `validation_accuracy`（仅 FMA） | 验证集曲目级准确率，模型选择参考 |
| `train_segments` / `test_segments`（仅 FMA） | 实际参与训练/测试的切片数 |

### 6.2 产物

| 路径 | 内容 |
|---|---|
| `runs/reports/{prefix}_{dataset}_{model}.json` | 完整指标 + 逐类明细 + `_note` 局限性声明 |
| `runs/reports/confusion_{dataset}_{prefix}_{model}.png` | 混淆矩阵，按真实类归一化，dpi=140，自动找 CJK 字体；本仓库共 **14 张**（12 张训练 + 2 张迁移），已全部嵌入 6.3 节 |
| `runs/reports/{prefix}_summary.md` | 同一特征来源下所有数据集/模型的两行汇总表 |
| `runs/models/{kind}_{dataset}_{model}.joblib` | 部署用模型包（见第 7 节） |

> `runs/reports_small/` 下另有 8 张早期 small 子集对照图（FMA / GTZAN 各若干张 + 迁移 2 张），口径与主线不同，按 README 的约定**不入库、不在本文嵌入**，以免与 6.3 节的 14 张混淆。

`prefix` 的规则：`kind == handcrafted` 时是 `baseline`，否则就是 `kind` 本身（如 `embed_mert95_L6-12`）。这就是文件名里既能看到 `baseline_fma_svm.json`、又能看到 `embed_mert95_L6-12_fma_logreg.json` 的原因。

### 6.3 结果

**FMA medium（官方 test，2 551 首 / 16 类）**

| 配置 | 准确率 | 宏平均 F1 | Top-3 |
|---|---:|---:|---:|
| 单层 + LogReg（初版，未加 class_weight） | 0.6558 | 0.4230 | 0.8503 |
| 单层 + LogReg + class_weight | 0.6100 | 0.4311 | 0.8142 |
| 单层 + MLP | 0.6507 | 0.4156 | — |
| **多层 L6-12 + LogReg** | 0.6633 | **0.4836** | 0.8510 |
| **多层 L6-12 + MLP** | **0.6758** | 0.4677 | — |

**FMA 混淆矩阵（test 集，16 类；图 6-1 ~ 6-6）**

**图 6-1　FMA · 多层 L6-12 + LogReg（acc 0.6633 / 宏 F1 0.4836）**

![FMA L6-12 LogReg 混淆矩阵](../runs/reports/confusion_fma_embed_mert95_L6-12_logreg.png)

**图 6-2　FMA · 多层 L6-12 + MLP（acc 0.6758 / 宏 F1 0.4677）**

![FMA L6-12 MLP 混淆矩阵](../runs/reports/confusion_fma_embed_mert95_L6-12_mlp.png)

**图 6-3　FMA · 单层 + LogReg（含 class_weight，acc 0.6100 / 宏 F1 0.4311）**

![FMA 单层 LogReg 混淆矩阵](../runs/reports/confusion_fma_embed_mert95_logreg.png)

**图 6-4　FMA · 单层 + MLP（acc 0.6507 / 宏 F1 0.4156）**

![FMA 单层 MLP 混淆矩阵](../runs/reports/confusion_fma_embed_mert95_mlp.png)

**图 6-5　FMA · 手工特征 + SVM（早期 8 类 / 786 首 small 子集，acc 0.4669 / 宏 F1 0.4655）**

![FMA 手工 SVM 混淆矩阵](../runs/reports/confusion_fma_baseline_svm.png)

**图 6-6　FMA · 手工特征 + HGB（早期 8 类 / 786 首 small 子集，acc 0.4746 / 宏 F1 0.4734）**

![FMA 手工 HGB 混淆矩阵](../runs/reports/confusion_fma_baseline_hgb.png)

**读图要点**

- **画法**：行为真实类别、列为预测类别；**颜色按真实类行归一化**（每行最深格 = 该行样本最常被判成的类），**格内数字是原始曲目数**，所以每行数字之和恒等于该类的 test 曲目数。判断「错得多不多」看颜色，判断「错了几首」看数字，两者不要混用。
- **小类的行天然「花」**：test 里 Easy Listening 只有 6 首、Blues 8 首、Country 18 首，整行只有个位数，看起来到处撒，其实是样本不足；它们在 JSON 里的 `per_class` F1 分别是 0 / 0.222 / 0.276，与图上一致，不是特征提取失败。
- **大类主导**：Rock（703 首）判对 574 首、Electronic（632 首）判对 491 首，两块对角线最宽，F1 0.81–0.82；Old-Time / Historic 的 51 首全对（F1 0.971），单格颜色最深，但它只有 51 首，对总体准确率贡献有限——看这张图时不要被单个最深的格子带偏。对应第 2.3 节「准确率被大类主导」。
- **LogReg vs MLP 的差别在小类**：Pop 的 F1 是 0.254（LogReg）vs 0.165（MLP），Country 是 0.276 vs 0.087——MLP 更偏向大类，正是第 4.2 节「MLP 不做类别平衡」的可视化后果。
- 图 6-5 / 6-6 是 **8 类 / 786 首**的早期 small 子集实验，类目与 16 类不同，**只能内部对照，不能与图 6-1 ~ 6-4 横向比**（见 6.4 第 1 条）。

**GTZAN（分层 5 折，999 首 / 10 类）**

| 配置 | 准确率 | 宏平均 F1 |
|---|---:|---:|
| 手工特征 + HGB | 0.8278 | 0.8269 |
| 手工特征 + SVM | 0.8228 | 0.8209 |
| 单层 + LogReg（初版） | 0.8689 | 0.8683 |
| 单层 + LogReg + class_weight | 0.8709 | 0.8703 |
| 单层 + MLP | 0.8599 | 0.8606 |
| **多层 L6-12 + LogReg** | **0.9099** | **0.9095** |
| 多层 L6-12 + MLP | 0.8969 | 0.8961 |

**GTZAN 混淆矩阵（5 折拼接 pooled，10 类；图 6-7 ~ 6-12）**

**图 6-7　GTZAN · 多层 L6-12 + LogReg（5 折均值 0.9099 / 宏 F1 0.9095）**

![GTZAN L6-12 LogReg 混淆矩阵](../runs/reports/confusion_gtzan_embed_mert95_L6-12_logreg.png)

**图 6-8　GTZAN · 多层 L6-12 + MLP（0.8969 / 0.8961）**

![GTZAN L6-12 MLP 混淆矩阵](../runs/reports/confusion_gtzan_embed_mert95_L6-12_mlp.png)

**图 6-9　GTZAN · 单层 + LogReg（0.8709 / 0.8703）**

![GTZAN 单层 LogReg 混淆矩阵](../runs/reports/confusion_gtzan_embed_mert95_logreg.png)

**图 6-10　GTZAN · 单层 + MLP（0.8599 / 0.8606）**

![GTZAN 单层 MLP 混淆矩阵](../runs/reports/confusion_gtzan_embed_mert95_mlp.png)

**图 6-11　GTZAN · 手工特征 + SVM（0.8228 / 0.8209）**

![GTZAN 手工 SVM 混淆矩阵](../runs/reports/confusion_gtzan_baseline_svm.png)

**图 6-12　GTZAN · 手工特征 + HGB（0.8278 / 0.8269）**

![GTZAN 手工 HGB 混淆矩阵](../runs/reports/confusion_gtzan_baseline_hgb.png)

**读图要点**

- 这是 5 折预测**拼在一起**后算的 pooled 混淆矩阵，不是某一折；每折各自的指标在 JSON 的 `folds[]` 里，汇总均值/标准差在 `accuracy_mean` / `macro_f1_mean`。
- 10 类各 100 首，所以**非对角格的数字就等于「每 100 首错几首」**，可以直接当百分比读。
- **rock 是所有配置里最弱的一类**：F1 从手工 HGB 的 0.667 到 L6-12 LogReg 的 0.804，始终垫底；错误主要流向 **country 与 disco**——手工 HGB 的 100 首 rock 里有 11 首判 country、8 首判 disco，到 L6-12 只剩 8 首和 1 首。classical 最强（0.96–0.99）。这与自建 7 类评测里「rock 边界最宽、最容易被邻类吸收」是同一现象。
- **从手工特征换到多层 MERT，图的形态从「整片撒」收敛到对角线**：图 6-11 / 6-12 的 rock、disco 行还明显散向邻类，图 6-7 已基本收拢。这是 0.82 → 0.91 这 9 个百分点在图上长什么样。
- LogReg 与 MLP 的差距比 FMA 上小（0.9099 vs 0.8969），因为 GTZAN 完全均衡、没有长尾可偏，第 4.2 节「MLP 未做平衡」在这里几乎无害。

**跨数据集迁移（FMA → GTZAN，3 共有类，300 首）**

| 特征 / 模型 | 准确率 | 宏平均 F1 | 随机线 |
|---|---:|---:|---:|
| 手工特征 + SVM | 0.5900 | 0.5655 | 0.333 |
| 预训练表征 + LogReg | **0.6467** | **0.6312** | 0.333 |

**迁移混淆矩阵（目标集 GTZAN，3 类，300 首；图 6-13 ~ 6-14）**

**图 6-13　FMA → GTZAN · 预训练表征 + LogReg（acc 0.6467 / 宏 F1 0.6312）**

![迁移 预训练表征 LogReg 混淆矩阵](../runs/reports/transfer_embed_mert95_logreg_fma2gtzan.png)

**图 6-14　FMA → GTZAN · 手工特征 + SVM（acc 0.5900 / 宏 F1 0.5655）**

![迁移 手工特征 SVM 混淆矩阵](../runs/reports/transfer_handcrafted_svm_fma2gtzan.png)

**读图要点**

- 两张图的口径完全一致（同一目标集、同一 3 类、同一 300 首），差别只在源特征，因此可以直接对照。
- **5.7 个百分点的差距几乎全部来自 hiphop**：预训练表征的 hiphop 是 94/100，手工特征只有 52/100（48 首判成 pop）；但 pop 上手工反而更强（96 vs 62）。也就是说两条特征在迁移场景里各有强弱，MERT 不是全面更好。
- **两张图共同的错误都是 rock → pop**（59 首 / 55 首），rock 召回只有 38%（图 6-13）与 29%（图 6-14）。迁移之后 rock 几乎失去独立边界，这与 6.3 内部实验中「rock 始终最弱」一脉相承，也是「跨数据集迁移不只丢录音风格、也丢类别边界」的直接证据。
- 3 类任务下随机线是 33.3%，所以「对角线明显粗于 1/3」才是「学到了流派」的证据；反过来，非对角格越大，说明越多的判对来自目标集的录音风格而不是流派本身。
- 这里的 `top3_accuracy` 恒为 1.0（只有 3 个类，Top-3 必然全中），**没有任何信息量**，不要拿它当指标。

### 6.4 读结果时的四个陷阱

1. **`baseline_summary.md` 里的 FMA 是早期 small 子集实验**（786 首 / 8 类 / 训练 71 290 切片），与 `embed_*` 的 FMA medium（2 551 首 / 16 类）**不是同一个任务**，不能横向比准确率。该文件保留是为了记录路线 A 的历史结果；路线 A 在 FMA medium 上的数字没有重跑。
2. **准确率与宏 F1 必须一起看**。FMA 上二者相差约 18 个百分点；只看准确率会把「冷门类全部失效」掩盖掉。
3. **SVC 的分数不是概率**。`softmax(decision_function)` 只是可聚合的单调变换，用它解释「置信度 58%」在统计上没有意义。
4. **GTZAN 数字偏乐观**。无艺术家信息 → 同艺术家跨折；且 GTZAN 的 1 000 首来自 2000–2001 年的固定唱片库，自身重复度高。

---

## 七、部署模型落盘

### 7.1 为什么单独保存一个模型

`fit_and_save()` 会在**该数据集的全部样本**（含 test）上重新训练一次，然后落盘：

```python
le = LabelEncoder().fit(meta["label"])
model = make_model(model_name, cfg.seed)
fit_model(model, X, le.transform(meta["label"]))   # X 包含 train/val/test 全部切片

joblib.dump({
    "model": model, "labels": list(le.classes_),
    "kind": kind, "dataset": dataset, "model_name": model_name,
    "backbone": backbone, "layers": layers, "dim": int(X.shape[1]),
}, runs/models/{kind}_{dataset}_{model_name}.joblib)
```

这样做的原因：报告用的模型刻意没见过 test，样本量少了 10% 左右；线上模型见过全部数据，通常更强。代价是**它无法复现报告里的指标**——报告指标只能来自只见过 train(+val) 的临时模型。

加 `--no-save-model` 可跳过这一步。

### 7.2 bundle 字段与推理契约

| 字段 | 作用 | 推理侧怎么用 |
|---|---|---|
| `model` | 已拟合的 sklearn Pipeline | 直接 `predict_proba` / `decision_function` |
| `labels` | 类别名，顺序与概率列一致 | 输出 Top-k 时按下标取名 |
| `kind` | 特征来源 | 决定 `featurize()` 走手工还是 embedding |
| `dataset` | 训练数据集 | 仅展示 |
| `model_name` | `svm/hgb/logreg/mlp` | 仅展示 |
| `backbone` | `mert95` 等 | 重建 `Embedder` |
| `layers` | `last` / `6-12` | 决定多层拼接方式 |
| `dim` | 特征维度 | 推理时校验，不匹配直接报错退出 |

推理侧的一致性检查（[`predict.py`](../src/ml/predict.py)）：

```python
if X.shape[1] != bundle["dim"]:
    sys.exit(f"特征维度不匹配：模型期望 {bundle['dim']}，实际 {X.shape[1]}")
```

`dim` 是 768 / 1 024 / 5 376 / 102，能挡住「训练用 L6-12、推理取了单层缓存」这类最常见的错配。

### 7.3 当前仓库里的模型

`runs/models/` 共 7 个 bundle：

| 文件 | 说明 |
|---|---|
| `handcrafted_fma_svm.joblib` / `handcrafted_fma_hgb.joblib` | 路线 A · FMA |
| `handcrafted_gtzan_svm.joblib` / `handcrafted_gtzan_hgb.joblib` | 路线 A · GTZAN |
| `embed_mert95_fma_logreg.joblib` | 单层 · FMA |
| `embed_mert95_gtzan_logreg.joblib` | 单层 · GTZAN |
| `embed_mert95_L6-12_fma_logreg.joblib` | 多层 · FMA（线上升级首选） |

---

## 八、跨数据集迁移训练

实现在 [`transfer.py`](../src/ml/transfer.py)，只回答一个问题：**模型学到的是流派，还是某个数据集的录音风格？**

协议：

1. 只保留两套数据归一化后共有的 3 类：`hiphop / pop / rock`；
2. `LabelEncoder().fit(["hiphop", "pop", "rock"])` **固定顺序**，让 3 类随机线恒为 33.3%，两个方向可比；
3. 在源数据集全部切片上 `fit`，直接在目标数据集上曲目级评估，**不做任何微调或适配**；
4. 输出 `train_dataset / test_dataset / train_tracks / random_baseline`。

结果（FMA → GTZAN）：

| 特征 | 准确率 | 宏 F1 | 相对随机线 |
|---|---:|---:|---:|
| 手工特征 | 0.5900 | 0.5655 | +25.7 pt |
| 预训练表征 | 0.6467 | 0.6312 | +31.3 pt |

两者都显著高于随机线，说明学到的**不只是**数据集指纹；但都低于同集指标（GTZAN 内部 0.87+），说明域偏移真实存在。反向 `--direction gtzan2fma` 同样支持。

> 注意：这两个 JSON 的 `_note` 写的是「FMA small」，对应早期实验。协议本身与 medium 一致。

---

## 九、训练与推理的接口

### 9.1 哪些配置必须两边一致

| 参数 | 训练侧 | 推理侧 | 不一致的后果 |
|---|---|---|---|
| `audio.sample_rate`（22050） | 手工特征 | `load(..., sr=22050)` | 维度不变但数值分布漂移，准确率下降 |
| `audio.segment_seconds`（3） | `per_seg` 计算 | 切片长度 | 特征统计口径改变 |
| `audio.clip_seconds`（30） | 只取前 30 秒 | v1 同样只取 30 秒 | v1/v2 采样范围不同但**单切片特征口径一致** |
| MERT `sr`（24 000） | `Embedder.sr` | bundle 里的 `backbone` 决定 | 必须由 bundle 驱动，不能手填 |
| `layers` | 缓存目录 + bundle | bundle 的 `layers` | 维度不匹配（768 vs 5 376） |
| 标准化参数 | `Pipeline` 内已拟合 | 同一个 Pipeline | 自动一致，无需额外处理 |

### 9.2 v2 为什么不重新训练

`predict-v2` 只改「取哪些 3 秒切片、怎么加权」。单切片特征提取方式、分类头、标签体系**完全没动**，所以：

- 任何已训练 bundle 可直接配 v2，不需要重训；
- v1/v2 的差异纯粹来自推理端的选段与融合，属于严格控制变量的对照实验；
- 反过来，若训练侧也改成「按段落采样训练」，就同时改变了两个变量，无法判断收益来源。

代价是 v2 需要解码整曲（而非前 30 秒），单曲多花约 1.9 秒做结构分析。详见 [段落切分与 predict v2 算法](segment_structure_and_predict_v2.md)。

### 9.3 一致性的自检清单

```bash
# 模型期望什么
python -c "import joblib;b=joblib.load('runs/models/embed_mert95_L6-12_fma_logreg.joblib');print(b['kind'],b['backbone'],b['layers'],b['dim'],len(b['labels']))"

# 缓存目录是否存在
ls runs/features/embed_mert95_L6-12/fma_medium | head

# 单曲试跑
python -m src.cli predict --audio song.mp3 --model-path runs/models/embed_mert95_L6-12_fma_logreg.joblib
```

---

## 十、常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `RuntimeError: 没有任何可用缓存，请先运行 cache-features` | `--kind` 与缓存目录名不一致 | 用 `--list-models` 或 bundle 的 `kind` 反查目录名 |
| `特征维度不匹配：模型期望 5376，实际 768` | 训练用多层、推理取了单层缓存 | 传 `--layers 6-12` 或换对应 bundle |
| `SVC` 报无 `predict_proba` | 代码已统一走 `softmax(decision_function)` | 无需处理；但别把该分数当概率解释 |
| FMA 上宏 F1 远低于准确率 | 长尾（21 : 7 103） | 看 `per_class`，冷门类 support 只有个位数 |
| 训练时内存被打满 | L6-12 全表约 4.5 GB | 关闭其他进程；或改单层 768 维 |
| 提特征几分钟没动静 | 单进程 GPU 在等 CPU 解码 | 用 `--num-shards` 多进程分片 |
| 中断后要重跑吗 | 缓存按 uid 跳过，训练不可断点 | 重跑特征会断点续跑；训练需整体重来 |
| 结果与 README 差一点 | 线程/浮点顺序差异 | 1e-6 量级，不改变结论；差 1 pt 以上才需查 |

---

## 十一、已知限制与后续方向

**已在文档中披露的限制**

1. **GTZAN 无艺术家信息**，同艺术家跨折，指标偏乐观；
2. **FMA 长尾极端**，16 类中 5 类测试样本不足 20 首，宏 F1 主要由中频类别决定；
3. **MLP 未做类别平衡**，长尾上系统性偏向大类；
4. **SVC 分数非校准概率**，不能当置信度用；
5. **路线 A 在 FMA medium 上未重跑**，现有 FMA 手工结果是早期 small 子集；
6. **部署模型见过 test**，其真实线上表现只能以 test 指标作为保守下界估计。

**尚未实施、值得做的**

| 方向 | 预期收益 | 备注 |
|---|---|---|
| MERT 末层微调（解冻 + 小学习率） | 通常 +3~8 pt | 需 GPU 训练，成本远高于线性探针 |
| 分层采样 / 类别均衡损失 | 提升宏 F1 | 对 FMA 长尾最直接 |
| 艺术家分组划分（换带 artist 元数据的数据） | 消除 GTZAN 泄漏 | 需要新数据源 |
| 概率校准（Platt / isotonic） | 让置信度可解释 | 需独立校准集，不能用 test |
| 显式数据增强（音高/时长扰动、SpecAugment） | 提升鲁棒性 | 与现有 10 切片多示例训练兼容 |
| FMA 标签层级合并（16 类 → 8 类） | 缓解长尾 | 需重新定义任务，结论不可与现表直接比 |

---

## 十二、代码索引

| 功能 | 位置 |
|---|---|
| 统一清单生成 | [`manifest.py`](../src/common/manifest.py) `build_manifest` / `_scan_fma` / `_scan_gtzan` |
| 手工特征 | [`features.py`](../src/common/features.py) `frame_features` / `segment_features` |
| 手工特征缓存 | [`cache.py`](../src/common/cache.py) `cache_features` / `load_features` |
| 预训练表征 | [`embedding.py`](../src/ml/embedding.py) `Embedder` / `cache_embeddings` / `parse_kind` |
| 模型与超参 | [`baseline.py`](../src/ml/baseline.py) `make_model` / `balanced_sample_weight` / `fit_model` |
| 打分与聚合 | [`baseline.py`](../src/ml/baseline.py) `scores_of` / `track_level`；[`metrics.py`](../src/common/metrics.py) `aggregate_by_track` |
| FMA 协议 | [`baseline.py`](../src/ml/baseline.py) `run_fma` |
| GTZAN 协议 | [`baseline.py`](../src/ml/baseline.py) `run_gtzan` |
| 部署模型落盘 | [`baseline.py`](../src/ml/baseline.py) `fit_and_save` |
| 迁移实验 | [`transfer.py`](../src/ml/transfer.py) `run_transfer` |
| 推理加载与校验 | [`predict.py`](../src/ml/predict.py) `featurize` / `predict_scores` |
| 全局配置 | [`configs/default.yaml`](../configs/default.yaml) |
