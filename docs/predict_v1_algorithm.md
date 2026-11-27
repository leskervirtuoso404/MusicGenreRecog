# predict v1 推理算法说明

> 对应实现：[`src/ml/predict.py`](../src/ml/predict.py)、[`src/common/features.py`](../src/common/features.py)、[`src/ml/embedding.py`](../src/ml/embedding.py)
>
> 训练期同口径：[`src/common/metrics.py`](../src/common/metrics.py) 的 `aggregate_by_track`
>
> 用途：单曲流派识别（`predict` 子命令），以及全部批量评测的基准口径

---

## 摘要

v1 是「固定窗口 + 等权平均」的最简方案：**只解码前 30 秒 → 切 10 个 3 秒片段 → 每片独立打分 → 10 片概率取算术平均 → 取概率最高的 k 个类别**。

它有三个刻意的性质：

1. **无超参**：窗口位置、切片数、聚合方式全部固定，任何模型跑出来都可直接比较；
2. **无随机性**：不采样、不增强，同一文件重复推理结果完全一致；
3. **训练/推理同口径**：训练评估时的曲目级聚合（`aggregate_by_track`）就是「切片得分求均值」，因此线下指标与线上行为没有偏差（no train/serve skew）。

代价是信息利用率低：一首 4 分钟的歌只看了约 1/8，且**永远是开头那一段**。这正是 v2 要解决的问题（见 [段落切分与 predict v2 算法](segment_structure_and_predict_v2.md)）。

---

## 一、整体链路

```
song.mp3
  │ ① 解码：soundfile 读 PCM → 声道均值 → soxr HQ 重采样 → float32
  │      手工路线 22 050 Hz（只读前 30 s）｜ MERT 路线 24 000 Hz（只读前 30 s）
  │ ② 切片：非重叠 3 s，满 30 s 得 10 片，不足的余量丢弃
  ├─ 路线 A（手工）：整段 STFT → 51 维帧级特征 → 每片 mean/std → 102 维
  └─ 路线 C（MERT）：每片进冻结 backbone → 768 维（或 L6-12 拼接 5376 维）
  │ ③ 切片级打分：predict_proba（无则 decision_function + softmax）
  │ ④ 曲目级聚合：P(c) = (1/T) Σ_t p_t(c)
  └─ ⑤ argmax → Top-k 类别 + 百分比
```

一条命令走完：

```bash
python -m src.cli predict --audio "song.mp3" --model-path runs/models/embed_mert95_gtzan_logreg.joblib --topk 3
```

---

## 二、输入：模型包（bundle）

`predict` 只接收一个 `.joblib` 文件，里面除分类器外还有推理所需的全部元信息（由 `train-baseline` 写入，见 [`save_model`](../src/ml/baseline.py)）：

| 字段 | 含义 | v1 中的用途 |
|---|---|---|
| `model` | sklearn 分类器（LogReg / SVC / HistGBDT / MLP） | 切片级打分 |
| `labels` | 训练时的类别列表（与 `LabelEncoder.classes_` 同序） | Top-k 输出时把下标翻译成流派名 |
| `kind` | 特征来源：`handcrafted` / `embed_mert95` / `embed_mert95_L6-12` | 决定走路线 A 还是 C |
| `backbone` | `mert95` / `mert330` / `ast` | 选哪个预训练模型 |
| `layers` | `last` / `6-12` / `6,9,12` | embedding 取哪几层 |
| `dim` | 训练时特征维度（102 / 768 / 5376） | 推理前做维度校验，不一致直接报错 |
| `dataset` | `gtzan` / `fma` | 仅用于打印与人工检查 |
| `model_name` | `logreg` / `svm` / `hgb` / `mlp` | 同上 |

> 因为 `kind` 已经编码了 backbone 与层号，调用方**不需要**再手动指定 `--kind`；也正因为如此，用错模型时不会"静默降级"，只会在维度校验处报错。

---

## 三、解码

实现：[`audio.load`](../src/common/audio.py)

```python
with sf.SoundFile(path) as f:
    native_sr = f.samplerate
    frames = int(max_seconds * native_sr) if max_seconds else -1
    data = f.read(frames=frames, dtype="float32", always_2d=True)
y = data.mean(axis=1)          # 立体声 → 单声道（简单算术平均）
y = _resample(y, native_sr, sr)  # soxr HQ；无 soxr 时回落 librosa.resample
```

| 环节 | 做法 | 说明 |
|---|---|---|
| 读取 | `soundfile`，`dtype="float32"` | 直接读 PCM，不经 ffmpeg |
| 截断 | `f.read(frames=30 × sr)` | **在解码层截断**，后 4 分钟根本不会被读入内存 |
| 单声道 | 各声道算术平均 | GTZAN 本就是单声道；FMA mp3 为立体声 |
| 重采样 | `soxr.resample(..., quality="HQ")` | 比 librosa 默认快且质量高；缺失时回落 |

采样率由路线决定，**不受 `audio.sample_rate` 配置影响**：

| 路线 | 采样率 | 依据 |
|---|---:|---|
| 手工特征 | 22 050 Hz | 与 GTZAN 原始规格一致，`features.*` 的频带参数按此设置 |
| MERT-v1-95M | 24 000 Hz | 模型预训练采样率，必须匹配 |
| AST | 16 000 Hz | 同上 |

---

## 四、切片

两条路线的切法在**物理上等价**（都是 10 段连续 3 秒），但实现位置不同：

### 4.1 手工路线：在帧上切（不切波形）

`segment_features` 先对整段 30 秒算一次帧级特征，再按帧数分段：

```
30 s × 22050 = 661 500 采样点
STFT（n_fft=2048, hop=512, center=True）→ 1292 帧
per_seg = round(3 × 22050 / 512) = 129 帧/片
n_seg   = floor(1292 / 129) = 10 片（余 2 帧丢弃）
```

> 实测：`frame_features` 返回 `(1292, 51)`，`segment_features` 返回 `(10, 102)`。

这样做的好处：**整首歌只做一次 STFT**。若先切音频再逐片提特征，要做 10 次 STFT，结果相同（均值与分段可交换）但慢数倍。

### 4.2 MERT 路线：在波形上切

`Embedder.embed_file` → `segment_audio`：

```
30 s × 24 000 = 720 000 采样点
n = 3 × 24 000 = 72 000 采样点/片
n_seg = floor(720 000 / 72 000) = 10 片
```

非重叠、不随机、不足一片的余量丢弃——与训练时的切法逐字节一致。

### 4.3 共同规则

| 规则 | 取值 | 影响 |
|---|---|---|
| 切片长度 | `audio.segment_seconds = 3` s | 约 1–2 小节，兼顾音色与节奏 |
| 重叠 | 无 | 保证 10 片覆盖 30 秒，不重复计权 |
| 起点 | 固定 0 秒 | 可复现；但也是「前奏偏差」的根源 |
| 片数 | 10（满 30 秒时） | 短于 30 秒则按实际长度向下取整 |

---

## 五、特征

### 5.1 路线 A：手工声学特征（102 维）

实现：[`frame_features`](../src/common/features.py) + `segment_features`

每次 STFT 后并行计算 10 组帧级特征，拼成 51 维：

| 特征块 | 维度 | 刻画的内容 |
|---|---:|---|
| MFCC（`n_mfcc=20`，输入为 log-mel dB） | 20 | 音色包络 / 频谱形状 |
| 频谱质心 | 1 | 明亮度 |
| 频谱带宽 | 1 | 频谱展宽 |
| 频谱滚降（rolloff） | 1 | 高频能量占比 |
| 频谱平坦度（flatness） | 1 | 噪声性 vs 调性 |
| 频谱对比度（contrast） | 7 | 峰值/谷值能量差，区分谐波结构 |
| 过零率（ZCR） | 1 | 打击感 / 噪声性 |
| RMS | 1 | 响度 |
| Chroma（STFT） | 12 | 音高类别分布（和声） |
| Tonnetz | 6 | 调性关系（五度/三度） |
| **合计** | **51** | |

每片把这 129 帧的 **均值与标准差** 拼起来：

```
x_t = [ mean_{129 帧}(F) ; std_{129 帧}(F) ] ∈ R^102
```

均值描述「这一段整体什么音色」，标准差描述「这一段内部变化多大」。102 维 float32 ≈ 408 B/片。

频带参数（`configs/default.yaml`）：`n_mels=128`、`n_fft=2048`、`hop_length=512`、`fmin=20`、`fmax=11025`、`top_db=80`。其中 `fmax = sr/2`，即不丢弃高频。

### 5.2 路线 C：MERT 预训练表征（768 / 5376 维）

实现：[`Embedder`](../src/ml/embedding.py)

- backbone **冻结**（`eval()` + `torch.no_grad()`），只当特征提取器；
- 每片 3 秒波形 → `AutoFeatureExtractor` → Transformer → 取 `last_hidden_state` 的**时间维均值**，得到 768 维；
- `layers="6-12"` 时用 forward hook 抓第 6~12 层，各自做时间维均值后**按层拼接** → 7 × 768 = 5376 维。

```
单层：  e_t = mean_time( h^(12) )            ∈ R^768
多层：  e_t = [mean_time(h^(6)) ; … ; mean_time(h^(12))] ∈ R^5376
```

注意是「先时间均值、再按层拼接」，不是把 token 展开拼接——维度不会随音频长度变化，才能喂给线性分类头。

---

## 六、切片级打分

实现：[`predict_scores`](../src/ml/predict.py)

```python
if hasattr(model, "predict_proba"):
    proba = model.predict_proba(X)          # (T, C)
else:
    proba = softmax(model.decision_function(X))
```

- **LogReg / HistGBDT / MLP** 自带 `predict_proba`，直接使用；
- **SVC(rbf)** 只有 `decision_function`（各类 margin），这里套一层 softmax。它只是把 margin 单调压到 (0,1) 且和为 1，**不是校准概率**——因此手工路线的置信度不能直接当概率读（100 首摇滚集上，GTZAN 手工-HGB 的错判置信度 58.3% 反而高于判对的 44.4%，属典型过度自信）。

类别顺序：`predict_proba` 的列顺序等于 `model.classes_`，而 bundle 里的 `labels` 在保存时就是同一个 `LabelEncoder` 的顺序，两者一致；推理**不再重排**。

---

## 七、曲目级聚合（等权平均）

```python
return proba.mean(axis=0)
```

数学形式（T 片、C 类）：

```text
P(c | track) = (1 / T) · Σ_{t=1..T} p_t(c)        c = 1..C
```

性质与解读：

| 性质 | 说明 |
|---|---|
| 是「软投票」 | 每片一票，但票的强度是概率幅度，而非硬标签 |
| 与训练期一致 | 训练评估用 `aggregate_by_track`（按 uid 求均值），公式完全相同 |
| 降低切片噪声 | T 个近独立估计取均值，方差约降为 1/T（假设独立；实际有相关性） |
| 不能消除系统性偏差 | 若 10 片都来自前奏，平均只会更"确信地"判错 |
| 对高置信片敏感 | 1 片 0.99 判 A + 9 片 0.51 判 B 时，均值仍可能选 A——这是概率平均而非多数投票 |

由此得到一个重要结论：**v1 的误差不是随机噪声，而是有方向的偏差**。100 首自建摇滚集里，25 首被 7 个模型同时判错，几乎全是「钢琴/木吉他开场」或「实验性前奏」的作品（Stairway to Heaven、Imagine、Let It Be、Hotel California 等）——它们的前 30 秒确实不像摇滚。v2 正是针对这一点改「取哪些片」。

---

## 八、Top-k 输出

```python
order = np.argsort(scores)[::-1][: max(1, topk)]
print(f"  {rank}. {labels[i]:<14s} {scores[i] * 100:6.2f}%")
```

输出示例（GTZAN 手工-HGB，10 类）：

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

> `Top-k` 只是展示；判定的始终是单一 Top-1 标签（本系统为单标签分类，不做多标签融合）。

---

## 九、参数与常量一览

| 参数 | 来源 | 默认 | 作用 |
|---|---|---|---|
| `audio.sample_rate` | 配置 | 22050 | 手工路线采样率 |
| `audio.clip_seconds` | 配置 | 30 | **只读前 N 秒** |
| `audio.segment_seconds` | 配置 | 3 | 切片长度 |
| `features.hop_length` | 配置 | 512 | 帧移，决定每片帧数 |
| `features.n_fft` | 配置 | 2048 | STFT 窗长 |
| `features.n_mels` | 配置 | 128 | log-mel 频带数（MFCC 输入） |
| `--topk` | CLI | 3 | 输出候选数 |
| `--model-path` | CLI | `runs/models/handcrafted_fma_svm.joblib` | 模型文件 |

---

## 十、复杂度与实测耗时

设切片数 `T=10`、特征维 `D`、类别数 `C`。

| 阶段 | 复杂度 | 说明 |
|---|---|---|
| 解码 | O(30 s × sr) | 只读前 30 秒，与歌曲总长无关 |
| 手工特征 | 1 次 STFT + 10 组算子 | 与 T 无关（整段算一次） |
| MERT 特征 | O(T × L²) × 12 层 | T=10 次前向，GPU |
| 分类头 | O(T × D × C) | 极小 |

实测（RTX 4070 Laptop，100 首摇滚，模型与特征器预热后，见 [`v1/summary.json`](../selfmade_testset_eval/rock_testset_eval/v1/summary.json)）：

| 口径 | 耗时 |
|---|---:|
| 单首（3 种特征 + 7 个模型） | 0.535 s（P90 0.566 s，最大 0.611 s） |
| 其中：MERT 单层特征 | 0.135 s |
| 其中：MERT L6-12 特征 | 0.135 s |
| 其中：手工 102 维特征 | 0.174 s |
| 其中：7 个模型打分合计 | ≈ 0.09 s |
| 100 首全量 | 53.7 s |

结论：v1 的时间几乎全在「解码 + 提特征」，分类头可以忽略。MERT 与 L6-12 耗时相同，说明瓶颈是 10 次前向的固定开销，拼接 7 层的额外成本很小。

---

## 十一、设计取舍

| 决策 | 理由 | 代价 |
|---|---|---|
| 只看前 30 秒 | 训练素材统一为 30 秒切片，推理必须与训练同分布 | 前奏偏差；长曲信息利用率低 |
| 3 秒固定切片 | 覆盖 1–2 小节，音色/节奏信息量的折中；与训练一致 | 不适合极慢（<40 BPM）或自由节拍 |
| 概率算术平均 | 无超参、可解释、与训练评估完全一致 | 无法按片段可信度调整权重 |
| 平均概率而非 logits | 概率有界 [0,1]，单片不会因 logit 极值压倒全局 | 概率平坦时区分度被压缩 |
| 不做置信度阈值 | v1 定位是基准，阈值策略留给上层业务 | 低置信预测也会照常输出 Top-k |

---

## 十二、已知限制

1. **前奏偏差（最主要）**：信息只来自 0–30 秒。intro 风格与全曲不一致时系统性失败，且 7 个模型会同时失败（测出 25/100）。
2. **短音频失败**：不足 3 秒直接报「无法解码或音频过短」；3–30 秒按实际长度向下取整片数。
3. **SVC 置信度不可用**：softmax(margin) 未校准，不能用于阈值筛选或跨模型比较。
4. **单标签**：一首歌只能得到一个流派，无法表达「Rock / Blues Rock」这类重叠。
5. **类别体系由模型决定**：GTZAN 10 类、FMA 16/8 类互相独立，跨模型比较同名类时才可直接对比。

---

## 十三、代码索引与复现

| 环节 | 位置 |
|---|---|
| CLI 与主流程 | [`src/ml/predict.py`](../src/ml/predict.py) |
| 解码 / 重采样 | [`src/common/audio.py`](../src/common/audio.py) |
| 手工帧特征与切片聚合 | [`src/common/features.py`](../src/common/features.py) |
| MERT embedding | [`src/ml/embedding.py`](../src/ml/embedding.py) |
| 训练期曲目级聚合 | [`src/common/metrics.py`](../src/common/metrics.py) |

```powershell
# 单曲
& '.venv\Scripts\python.exe' -m src.cli predict --audio "song.mp3" --topk 3

# 列出可用模型
& '.venv\Scripts\python.exe' -m src.cli predict --list-models

# 100 首自建摇滚集批量评测（v1）
& '.venv\Scripts\python.exe' selfmade_testset_eval\rock_testset_eval\v1\run_eval.py
```
