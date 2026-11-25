# v1 / v2 推理采样策略对比（13 首长曲）

> 目标：在**同一套已训练模型**上，只替换「取哪些 3 秒切片 + 如何聚合」，量化结构感知采样（v2）相对前 30 秒等权平均（v1）带来的变化。

---

## 1. 实验设置

### 1.1 两种采样策略

| 项目 | v1（基线，`src/ml/predict.py`） | v2（`src/ml/predict_v2.py`） |
|---|---|---|
| 取片位置 | 音频**前 30 秒**连续取片 | 先做结构分析，取**高能量段 / 中能量段 / 首段** |
| 取片数量 | 10 × 3 s = 30 s | 目标 5 + 4 + 3 = 12 × 3 s = 36 s（段不够长时自动减少） |
| 切片长度 | 3 s | 3 s（与训练完全一致，未改） |
| 聚合方式 | 切片概率**算术平均** | 段内均值 → 熵置信度修正 → 归一化权重 → **加权求和** |
| 基础权重 | 每片 0.1（等权） | 0.45 / 0.35 / 0.20 |
| 失败回退 | — | 结构分析不可用 / 有效段 < 2 → 回退 v1 口径 |

v2 的段间权重为

```
w_g = (base_g * c_g) / Σ(base * c),   c_g = clip(1 - H(p_g)/log C, 0.7, 1)
```

即「自己都说不准的段自动降权」，`c_g` 下界 0.7 防止单段被完全抹掉。

### 1.2 模型与数据

模型**直接复用** `runs/models/` 下已训练好的产物（本次不重训，以保证与既有实验结论严格可比）：

| 路线 | 模型文件 | 特征 | 类别数 | 训练集 |
|---|---|---|---:|---|
| MERT 路线 | `embed_mert95_L6-12_fma_logreg.joblib` | MERT-v1-95M 第 6–12 层拼接（5376 维） | 16 | FMA medium |
| 手工路线 | `handcrafted_fma_svm.joblib` | librosa 手工特征（204 维） | 8 | FMA small |

训练时对应的官方评估指标（来自 `runs/reports/*.json`）：

| 路线 | 曲目数 | Accuracy | Macro-F1 | Top-3 | 验证集 Acc | 训练/测试切片 |
|---|---:|---:|---:|---:|---:|---|
| MERT L6-12 + LogReg | 2551 | **0.6633** | **0.4836** | 0.8510 | 0.6948 | 209,363 / 24,087 |
| 手工特征 + SVM | 786 | **0.4669** | **0.4655** | 0.7761 | 0.5235 | 71,290 / 7,860 |

> 环境：`torch 2.11.0+cu128`，`cuda.is_available()=True`，GPU 为 **NVIDIA GeForce RTX 4070 Laptop GPU**。
> MERT embedding 提取与推理走 CUDA；结构分析（librosa）与手工特征走 CPU；分类头为 sklearn（CPU）。
> 复跑指令见文末第 8 节。

### 1.3 测试歌曲

`toBRecog/mp3/` 下 13 首**全长**歌曲（时长约 2–6 分钟），与本项目此前 BPM / 调式 / 段落分析所用集合一致。
人工粗标 `ref_genre` 仅用于观察趋势，**不是金标准**；`Lunak - Cherry Candy` 无可靠标注，记 `—`，不计入命中率统计。

---

## 2. 过程性结果

### 2.1 产物

```
toBRecog/v1_vs_v2/
├── run_compare.py                 # 批跑脚本（可 --figures-only 只重画图）
├── per_song.csv                   # 逐曲 × 逐路线的完整过程记录（26 行）
├── summary.json                   # 各路线汇总指标
├── raw/<route>/<song>/v1.json     # v1 完整输出：top-k、全类概率、切片数、耗时
├── raw/<route>/<song>/v2.json     # v2 完整输出：+ 结构、段落序列、采样计划、权重、置信度、一致性
├── figures/f01..f05.png           # 5 张对比图
└── report.md                      # 本文件
```

`v2.json` 中每条记录都保留了**完整采样计划**（组名、段序号、段边界、窗口区间、能量、切片数、基础权重）以及**段间一致性**，可逐曲复核。

### 2.2 逐曲结果 · MERT 路线（16 类）

| 歌曲 | 参考 | v1 Top-1 | v2 Top-1 | 判定 | 一致性 | 段数 | 切片 v1/v2 |
|---|---|---|---|---:|---:|---:|
| AC_DC - Rock N Roll Train | Rock | Rock 62.0% | **Rock 72.0%** | ✓ → ✓ | 1.00 | 15 | 10 / 12 |
| Keeno - Communications | Electronic | Electronic 86.2% | **Electronic 89.2%** | ✓ → ✓ | 1.00 | 17 | 10 / 8 |
| Logic - man i is | Hip-Hop | Hip-Hop 60.8% | **Hip-Hop 84.2%** | ✓ → ✓ | 0.85 | 17 | 10 / 10 |
| Lunak - Cherry Candy | — | Electronic 72.5% | Electronic 71.8% | — | 1.00 | 10 | 10 / 12 |
| Michael Jackson - Beat It | Pop | Pop 35.6% | Rock 54.9% | ✓ → **✗** | 0.81 | 14 | 10 / 12 |
| Michael Jackson - Whatever Happens | Pop | Experimental 44.3% | **Pop 35.5%** | ✗ → **✓** | 0.35 | 19 | 10 / 12 |
| Radiohead - Fake Plastic Trees | Rock | Folk 43.2% | **Rock 32.3%** | ✗ → **✓** | 0.45 | 20 | 10 / 11 |
| Tobu - Return To The Wild | Electronic | Pop 40.8% | **Electronic 54.0%** | ✗ → **✓** | 0.53 | 13 | 10 / 10 |
| 周杰伦 - 青花瓷 | International | Instrumental 32.3% | Pop 61.7% | ✗ → ✗ | 0.79 | 14 | 10 / 11 |
| 方大同 - 1234567 | Soul-RnB | Folk 45.1% | Pop 50.5% | ✗ → ✗ | 1.00 | 18 | 10 / 11 |
| 方大同 - 每天每天 | Soul-RnB | Pop 40.7% | Hip-Hop 39.6% | ✗ → ✗ | 0.80 | 16 | 10 / 11 |
| 王菲 - 季候风 | International | Folk 34.1% | Pop 43.6% | ✗ → ✗ | 0.80 | 18 | 10 / 11 |
| 草东没有派对 - 空 | Rock | Rock 85.4% | **Rock 83.7%** | ✓ → ✓ | 1.00 | 8 | 10 / 8 |

### 2.3 逐曲结果 · 手工特征路线（8 类）

| 歌曲 | 参考 | v1 Top-1 | v2 Top-1 | 判定 | 一致性 | 切片 v1/v2 |
|---|---|---|---|---:|---:|
| AC_DC - Rock N Roll Train | Rock | Rock 60.7% | **Rock 65.8%** | ✓ → ✓ | 1.00 | 10 / 12 |
| Keeno - Communications | Electronic | Experimental 52.2% | **Electronic 61.2%** | ✗ → **✓** | 1.00 | 10 / 8 |
| Logic - man i is | Hip-Hop | Hip-Hop 40.5% | **Hip-Hop 48.5%** | ✓ → ✓ | 0.80 | 10 / 10 |
| Lunak - Cherry Candy | — | Pop 48.8% | Pop 52.9% | — | 0.65 | 10 / 12 |
| Michael Jackson - Beat It | Pop | Experimental 20.3% | International 28.3% | ✗ → ✗ | 0.20 | 10 / 12 |
| Michael Jackson - Whatever Happens | Pop | Instrumental 35.5% | Rock 30.2% | ✗ → ✗ | 0.45 | 10 / 12 |
| Radiohead - Fake Plastic Trees | Rock | Folk 45.9% | Folk 37.0% | ✗ → ✗ | 0.55 | 10 / 11 |
| Tobu - Return To The Wild | Electronic | Experimental 28.5% | Hip-Hop 26.9% | ✗ → ✗ | 0.45 | 10 / 10 |
| 周杰伦 - 青花瓷 | International | Folk 35.8% | Pop 25.2% | ✗ → ✗ | 0.45 | 10 / 11 |
| 方大同 - 1234567 | Soul-RnB | Pop 30.1% | International 32.9% | ✗ → ✗ | 0.45 | 10 / 11 |
| 方大同 - 每天每天 | Soul-RnB | Instrumental 43.5% | Pop 38.6% | ✗ → ✗ | 0.80 | 10 / 11 |
| 王菲 - 季候风 | International | International 33.9% | **International 38.1%** | ✓ → ✓ | 0.80 | 10 / 11 |
| 草东没有派对 - 空 | Rock | Rock 39.1% | **Rock 46.8%** | ✓ → ✓ | 0.56 | 10 / 8 |

> 注：该模型只有 8 类（FMA small），不含 `Soul-RnB`，因此「参考 Soul-RnB」的两首天然无法命中，这属于**模型类别覆盖**问题，与本轮采样策略无关。

### 2.4 单曲采样计划示例（MERT 路线 · Radiohead - Fake Plastic Trees）

结构分析得到 20 段，序列 `A A B B C D E E E C F E E E E C C A E C`，v2 实际取样：

| 组 | 段# | 段区间 | 窗口 | 段内能量 | 切片 | 基础权重 | 段内 Top-1 |
|---|---:|---|---|---:|---:|---:|---|
| 高能量段 | 6 | 84.2–99.6 s | 84.4–99.4 s | −13.7 dB | 5 | 0.45 | **Rock** 57.6% |
| 中能量段 | 3 | 46.8–58.3 s | 46.8–55.8 s | −18.0 dB | 3 | 0.35 | Pop 45.3% |
| 首段 | 0 | 0.0–20.8 s | 5.9–14.9 s | −20.6 dB | 3 | 0.20 | Folk 69.5% |

融合结果 **Rock 32.3%** vs Pop 31.9%、Folk 23.2%，段间一致性 0.45。
对照 v1：前 30 秒（只有前奏段）→ **Folk 43.2%**。
这正是 v2 想解决的问题——**前 30 秒往往只有前奏，不代表全曲的流派身份**。

---

## 3. 汇总对比

| 指标 | MERT v1 | MERT v2 | 手工 v1 | 手工 v2 |
|---|---:|---:|---:|---:|
| Top-1 命中（12 首可判） | 5 | **7** | 4 | **5** |
| Top-3 命中（12 首可判） | 6 | **9** | 5 | **7** |
| Top-1 平均置信度 | 0.525 | **0.595** | 0.396 | **0.410** |
| Top-1 置信度中位数 | 0.443 | **0.549** | 0.391 | 0.381 |
| Top-1 标签变更数（/13） | — | 8 | — | 7 |
| 段间一致性 均值 / 中位数 | — | 0.798 / 0.810 | — | 0.628 / 0.563 |
| 切片总数（13 首） | 130 | 139 | 130 | 139 |
| 单曲耗时 均值 | 0.13 s | 1.91 s | 0.22 s | 1.80 s |
| 回退 v1 次数 | — | 0 | — | 0 |

MERT 路线命中变化明细：**3 首由错转对**（Whatever Happens、Fake Plastic Trees、Return To The Wild），**1 首由对转错**（Beat It），净 **+2**；Top-3 命中 6 → 9，净 +3。

### 3.1 图表

![段间一致性](figures/f01_agreement.png)

**f01** 每首歌曲 v2 三段投票的加权一致性。红色为回退到 v1（本次 26 次推理无一回退）。MERT 路线一致性最低的两首（Whatever Happens 0.35、Fake Plastic Trees 0.45）恰好是 v1 误判、v2 纠正的曲目——段间分歧大，说明前 30 秒确实不代表全曲。

![置信度对比](figures/f02_confidence.png)

**f02** 同一首歌 v1 与 v2 的 Top-1 概率。MERT 路线 13 首中 8 首上升（原先置信度越低的上调越多），均值由 0.525 升到 0.595；手工路线也是 8 升 5 降，但幅度只有 +0.014。

![采样构成](figures/f03_slices.png)

**f03** v2 每首歌的切片构成。13 首中 4 首取满 5/4/3 = 12 片，其余因段落长度不足略少（如 Keeno 高能量段只有 10.96 s → 3 片；草东《空》首段与高能量段重合，仅 2 组共 8 片），此时按实际权重重新归一。

![耗时对比](figures/f04_timing.png)

**f04** 单曲推理耗时。v2 的额外开销几乎全部来自**结构分析**（约 1.5–2 s），特征与推理部分与 v1 同量级。

![标签变更](figures/f05_label_change.png)

**f05** 两条路线 Top-1 的「保持 / 变更」计数。

---

## 4. 关键发现

1. **v2 提升的是「准确率」与「置信度」，两条路线方向一致。**
   MERT 路线 Top-1 +2、Top-3 +3、平均置信度 +0.070；手工路线 Top-1 +1、Top-3 +2、置信度 +0.014。
   变化幅度与模型本身强度正相关：**模型越强，多段采样的收益越明显**。

2. **命中率提升主要来自「前 30 秒只是前奏」的歌曲。**
   Fake Plastic Trees（前奏 Folk → 全曲 Rock）、Return To The Wild（前奏 Pop → 全曲 Electronic）、Whatever Happens（前奏偏 Experimental → 全曲 Pop）都是典型例子。
   这与 v2 的设计假设完全吻合：**前奏的器乐编制/能量水平常与主歌副歌不同**。

3. **反向案例：Beat It 从 Pop 变 Rock。**
   该曲吉他 riff 极强，高能量段（0.45 权重）主导判为 Rock，把 v1 勉强正确的 Pop（35.6%）推出去了。说明**能量最高段并不总是流派代表段**——这是 v2 的结构性风险。

4. **「置信度修正」在手工路线上完全失效。**
   手工 SVM 的 8 类概率分布普遍平坦，归一化熵接近 1，`1 − H/log C` 全部被 `clip` 到 0.7 下界，等价于**未启用置信度加权**（13 首全部如此）。
   MERT 路线因分布更尖锐，部分歌曲才真正生效（如 Keeno 三段置信度 0.947 / 0.834 / 0.711，权重由 0.45/0.35/0.20 调整为 0.495/0.339/0.165）。
   → 若要继续优化，建议把置信度改为基于 **Top-1 概率** 或 **Top1−Top2 margin** 的形式，对平坦分布更敏感。

5. **段落不足会导致切片缺席，但不会破坏流程。**
   段长 < 目标窗口时按 `floor(len/3)` 取片，并丢弃无法承载的组后**重新归一权重**（如草东《空》只剩高能量 + 中能量两组，权重 0.563 / 0.437）。13 首中无一次回退，说明回退路径只在极短音频（< 30 s）上才会触发。

6. **代价是单曲耗时约 ×10（0.13 s → 1.91 s）。**
   全部增量来自结构分析。对离线批处理可接受；若要实时化，需缓存结构分析结果或改用更轻的段落检测。

7. **人工粗标本身影响结论，需谨慎解读。**
   例如「青花瓷」被标为 International，而 v2 判为 Pop —— 从华语流行的角度并非离谱。若采用更宽松的口径，MERT v2 的命中数还会更高。**本章所有命中率仅用于比较 v1/v2 的相对趋势，不作为模型精度的绝对结论。**

---

## 5. 结论

- 在**完全相同的模型、特征与 3 秒切片长度**下，仅改变采样位置与聚合方式，v2 即带来可观测的提升：MERT 路线 Top-1 5→7、Top-3 6→9、平均置信度 0.525→0.595；手工路线 Top-1 4→5、Top-3 5→7。
- 提升的机制清晰可解释：v1 只看前 30 秒，遇到「前奏 ≠ 全曲风格」的歌曲系统性失准；v2 用高能量段 + 中能量段 + 首段覆盖全曲，把判断建立在**反复出现的段落**上。
- 风险同样明确：以能量为唯一选段依据会偏向「最响的段落」，对以 riff 驱动的摇滚可能过判（Beat It）。后续可引入段落重复度（`cluster` 出现频次）替代纯能量排序。
- 置信度修正目前只在强模型上生效，弱模型上退化为常数权重，需要换用对平坦分布更敏感的度量。
- 综上，**推荐把 v2 作为默认推理路径**（准确率与置信度均更优），同时保留 v1 作为低成本 / 短音频的兜底（v2 内部已内置回退）。

---

## 6. 局限

1. 只有 13 首、12 首有粗标，样本量不足以给出统计显著结论；粗标本身也存在口径争议。
2. 两条路线类别空间不同（16 类 vs 8 类），命中率不能横向比较，只能纵向比较各自 v1→v2。
3. FMA 训练素材仅 30 秒，模型对「全长歌曲的结构差异」没有直接学习过，v2 的收益来自推理端信息利用，而非模型能力提升。
4. 结构分析耗时约 1.5–2 s/首，未做优化。

---

## 7. 复现

```powershell
# 全量批跑（13 首 × 2 路线 × v1/v2），生成 CSV / JSON / 图
& '.venv\Scripts\python.exe' toBRecog\v1_vs_v2\run_compare.py

# 只根据已有 per_song.csv 重画图
& '.venv\Scripts\python.exe' toBRecog\v1_vs_v2\run_compare.py --figures-only

# 单曲 v2（含完整采样计划）
& '.venv\Scripts\python.exe' -m src.cli predict-v2 `
    --audio "toBRecog/mp3/Radiohead - Fake Plastic Trees.mp3" `
    --model-path runs/models/embed_mert95_L6-12_fma_logreg.joblib --topk 5
```

若需重训模型（本次为复用既有产物）：

```powershell
& '.venv\Scripts\python.exe' -m src.cli cache-embeddings --backbone mert95 --layers 6-12 --device cuda:0
& '.venv\Scripts\python.exe' -m src.cli train-baseline --dataset fma --kind embed_mert95_L6-12 --model logreg
& '.venv\Scripts\python.exe' -m src.cli train-baseline --dataset fma --kind handcrafted --model svm
```
