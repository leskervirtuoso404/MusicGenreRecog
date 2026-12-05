# 自建 7 流派测试集「全类」评测报告（v1 / v2）

> 脚本：[run_eval_7class.py](file:///d:/Desktop/program/Music%20Genre%20Recog/selfmade_testset_eval/run_eval_7class.py)
> 数据：`D:\Desktop\program\ncmWS\genre_testset\dataset\<genre>\*.mp3`
> 产物：`selfmade_testset_eval\<genre>_testset_eval\{v1,v2}\`、`selfmade_testset_eval\all_genres_testset_eval\{v1,v2,compare}\`
> 图：全文共 **44 张**——第 5–10 节是 23 张 7 类评测图（含 2 张四项得分图），第 11 节是 21 张单类 rock 历史图（v1 / v2 / v2.1a / v2.1b）。所有图都嵌在它所对应的小节里，并紧跟读图说明。

---

## 0. 结论摘要

| 结论 | 数据 |
|---|---|
| 最强模型是 **GTZAN·MERT-L12** | v1 Top-1 47.4%，v2 **50.0%**（随机基线 14.3%，约 3.5 倍） |
| v2 整体优于 v1 | 7 个模型平均 Top-1 35.0% → 40.0%（**+5.0 pt**）；只覆盖 7 类的 5 个模型平均 **+4.2 pt** |
| v2 的唯一退步 | GTZAN·手工-HGB Top-1 40.9% → 39.0%（−1.9 pt，宏 F1 仍 +1.1） |
| 最难的类别是 **Blues** | 最佳模型召回仅 8–12%；多数模型把 blues 判成 rock / jazz |
| 最容易的类别是 **Classical** | 7 类模型召回 96–100%，分布图几乎只剩两段 |
| 主要混淆区是 **country ↔ pop ↔ rock** 三角 | 例如 v1 中 MERT-L12 把 20 首 rock 判成 country、26 首 country 判成 pop |
| 标签空间不匹配是最大结构性问题 | FMA 16 类模型有 25–39% 的预测落到「其他」；FMA 手工 8 类模型有 41–58% 落到「其他」，Top-1 只有 20–27% |
| **Rock 是被过度预测最多的类别** | v2 共 769 次判成 rock，只有 349 次对（精确率 45%）；误判来源 country 169、blues 148（见 6.4） |

---

## 1. 评测目的与口径变化

`rock_testset_eval/v1`、`v2` 是**单类**评测：测试集只有 rock，指标回答「这首歌被判成 rock 了吗」。
本次改为**全类**评测：7 个流派的歌曲混在一起，模型必须回答「它是这 7 个里的哪一个」，并给出 7×7 混淆矩阵，从而看清误判的具体去向（而不是只知道「判错了」）。

单类评测仍完整保留在 `rock_testset_eval/*` 下，本次新增产物统一带 `7class_` 前缀，两者互不覆盖。

---

## 2. 数据

| 项 | 内容 |
|---|---|
| 目录 | `D:\Desktop\program\ncmWS\genre_testset\dataset` |
| 流派 | blues / classical / country / hiphop / jazz / pop / rock |
| 数量 | 每类 100 首，共 **700 个文件** |
| 真值来源 | 目录名（未使用 `testset_all.csv`，该表仅覆盖 rock 元数据） |
| 已知重复 | `Chuck Berry - Johnny B. Goode.mp3` 同时出现在 `blues` 与 `rock` 目录，实际独立曲目 699 首；评测仍按 700 条样本计，影响可忽略（<0.15%） |

---

## 3. 两种推理口径

| | v1 | v2 |
|---|---|---|
| 取片 | 全曲**前 30 秒** → 10 个不重叠 3 s 切片 | 先做结构分析，再按能量分组取片 |
| 采样计划 | 等权 | 高能量段 15 s / 5 片（权重 0.45）＋ 中能量段 12 s / 4 片（0.35）＋ 首段 9 s / 3 片（0.20） |
| 聚合 | 切片概率算术平均 → argmax | 段内均值 → 熵置信度修正 `c=clip(1−H/logC, 0.7, 1)` → 归一化权重 → 加权求和 |
| 平均切片数 | 10.0 | 10.4 |
| 实现 | `src/ml/predict.py`（`predict_scores`） | `src/ml/predict_v2_fast.py`（与 `predict_v2` 逐项一致的加速版） |

v2 的加速版只在**工程层面**复用整曲解码与特征（一次解码、按特征规格去重、一次前向多 hook），采样与加权逻辑与 `predict_v2` 完全相同。

---

## 4. 标签映射与指标定义

### 4.1 标签归一 `canon()`

```text
标签 → 小写 → "hip hop"/"hip-hop" 统一为 hiphop
      → 属于 {blues, classical, country, hiphop, jazz, pop, rock} 则保留
      → 否则归入「其他」
```

`其他` 是一个**兜底列**，代表「模型输出的是本测试集没有的流派」：

| 模型 | 标签空间 | 「其他」实际吸收的类别 |
|---|---|---|
| GTZAN（10 类） | blues…rock + disco / metal / reggae | disco、metal、reggae |
| FMA（16 类） | 16 类含 Soul-RnB、Electronic、Folk、Instrumental… | 9 个非 7 类流派 |
| FMA 手工（8 类） | Electronic / Experimental / Folk / Hip-Hop / Instrumental / International / Pop / Rock | 5 个非 7 类流派，且**完全没有 blues / classical / country / jazz** |

### 4.2 指标

- **Top-1**：`pred_canon == 真实流派` 的比例（主指标）
- **Top-3**：真实流派出现在 top-3 中的比例
- **macro F1 (7 类)**：7 个类别的 F1 算术平均；模型没覆盖的类别按 F1=0 计入（`其他` 不参与）
- **macro F1 (covered)**：只在模型标签空间真正覆盖到的类别上平均，用于公平比较 8 类模型
- **随机基线**：1/7 ≈ 14.3%
- **混淆矩阵**：行=真实流派，列=预测流派，**额外加一列「其他」**，因此是 7×8

---

## 5. 总体结果

### v1

| 模型 | 覆盖类 | Top-1 | Top-3 | 宏F1(7) | 相对随机 |
|---|---|---|---|---|---|
| GTZAN · MERT-L12 | 7 | **47.4%** | **74.3%** | **47.8%** | 3.32× |
| GTZAN · 手工-HGB | 7 | 40.9% | 63.3% | 37.7% | 2.86× |
| GTZAN · 手工-SVM | 7 | 40.3% | 69.9% | 40.6% | 2.82× |
| FMA · MERT-L6-12 | 7 | 38.7% | 57.1% | 40.2% | 2.71× |
| FMA · MERT-L12 | 7 | 38.1% | 52.4% | 36.5% | 2.67× |
| FMA · 手工-HGB | 3 | 20.0% | 32.0% | 20.1% | 1.40× |
| FMA · 手工-SVM | 3 | 19.9% | 31.6% | 20.0% | 1.39× |

### v2

| 模型 | 覆盖类 | Top-1 | Top-3 | 宏F1(7) | 相对随机 |
|---|---|---|---|---|---|
| GTZAN · MERT-L12 | 7 | **50.0%** | **78.0%** | 49.6% | 3.50× |
| GTZAN · 手工-SVM | 7 | 48.6% | 76.6% | **50.5%** | 3.40× |
| FMA · MERT-L6-12 | 7 | 45.9% | 64.6% | 44.9% | 3.21× |
| FMA · MERT-L12 | 7 | 42.9% | 60.1% | 37.6% | 3.00× |
| GTZAN · 手工-HGB | 7 | 39.0% | 67.6% | 38.7% | 2.73× |
| FMA · 手工-HGB | 3 | 27.3% | 40.3% | 25.1% | 1.91× |
| FMA · 手工-SVM | 3 | 26.4% | 38.9% | 23.9% | 1.85× |

> 「覆盖类 = 3」指 FMA 手工模型的 8 类标签空间里只包含 hiphop / pop / rock 三个测试流派，
> 其余四个流派无论怎么判都不可能命中，因此它的宏 F1(7) 是被结构性压低的；
> 若只看它覆盖的 3 个类（`macro_f1_covered`）：v1 为 0.465 / 0.468，v2 为 0.558 / 0.585。

### 图：各模型整体指标

**图 5-1　整体指标（v1）**

![v1 各模型 Top-1 / Top-3 / 宏 F1](all_genres_testset_eval/v1/figures/f03_accuracy.png)

**图 5-2　整体指标（v2）**

![v2 各模型 Top-1 / Top-3 / 宏 F1](all_genres_testset_eval/v2/figures/f03_accuracy.png)

**图 5-3　四项整体得分（v1）**

![v1 各模型准确率 / 宏精确率 / 宏召回率 / 宏 F1](all_genres_testset_eval/v1/figures/f04_model_scores.png)

**图 5-4　四项整体得分（v2）**

![v2 各模型准确率 / 宏精确率 / 宏召回率 / 宏 F1](all_genres_testset_eval/v2/figures/f04_model_scores.png)

**读图与观察（图 5-1 / 5-2：Top-1 / Top-3 / 宏 F1）**

- 每模型三根柱：Top-1（深蓝）、Top-3（浅蓝）、宏 F1(7)（红）；Top-1 柱顶标注数值，虚线为 14.3% 随机基线。
- **Top-3 与 Top-1 的落差反映「候选排序质量」**：GTZAN·MERT-L12 为 28 pt（50.0 → 78.0），FMA 手工模型只有 12–13 pt（26.4 → 38.9 / 27.3 → 40.3）。落差大意味着答案常常进了候选但排不到第一，这部分是重排序 / 融合可以吃到的空间；落差小说明连候选都没进，靠排序救不回来。
- **宏 F1 与 Top-1 的高低关系反映类别均衡度**：GTZAN·手工-SVM 的宏 F1（50.5）高于自己的 Top-1（48.6），因为它在各类上比较平均；FMA·MERT-L12 的宏 F1（37.6）低于 Top-1（42.9），因为它对某些类几乎无能，被 0 拉低了平均。
- v1 → v2 的柱形变化：Top-1 与 Top-3 在 7 个模型上几乎整体抬升，只有 GTZAN·手工-HGB 的 Top-1 柱略降；宏 F1 的红柱在 GTZAN·手工-SVM 上抬得最明显（40.6 → 50.5）。
- 这张图只适合横向比较整体强弱，定位错误方向看第 6、7 节。

**读图与观察（图 5-3 / 5-4：四项指标）**

- 每个模型 4 根柱：**准确率（深蓝，= Top-1）**、**宏精确率（中蓝）**、**宏召回率（浅蓝）**、**宏 F1（红）**，都按 7 个目标类别做宏平均。
- **准确率与宏召回率必然等高**，这不是画错：每首曲目只属于一个流派，且 7 类各 100 首，宏召回率 = Σ各类召回 / 7 = 判对数 / 700 = 准确率。也就是说在「单标签 + 类别均衡」的测试集上，召回率不提供准确率以外的新信息。
- **宏精确率普遍高于准确率**（v2：GTZAN·MERT-L12 60.7 vs 50.0、FMA·MERT-L6-12 62.2 vs 45.9），原因是精确率只统计 7 个目标类别、**不统计「其他」列**——模型把大量样本丢进「其他」时，这些不算 7 类的假阳性，精确率就被抬高。所以精确率不能单独看，必须与「其他」占比（第 6.1 节）一起读。
- **宏 F1 是最保守的一列**，它同时惩罚「某类几乎不输出」和「输出得不纯」。例如 FMA·MERT-L12（v2）准确率和精确率分别是 42.9 / 55.7，但宏 F1 只有 **37.6**，因为它的 country、blues 两列只判了 6 首、2 首，这两类的 F1 接近 0，直接把均值拉下来。
- **8 类模型是结构性压低**：FMA 手工两个模型的精确率（22.8 / 24.2）低于自己的准确率（26.4 / 27.3），因为它们从未输出 classical / blues / country / jazz，这 4 类按「预测 0 个」计入宏平均。
- 所以三张图要合看：图 5-1 / 5-2（Top-3）看「答案有没有进候选」，图 5-3 / 5-4 看「判得准不准、偏不偏」，第 6 节看「错到哪里去」。

---

## 6. 混淆矩阵

### 6.1 最佳模型 GTZAN·MERT-L12（v2）

| 真实 \ 预测 | blues | classical | country | hiphop | jazz | pop | rock | 其他 | 召回 |
|---|---|---|---|---|---|---|---|---|---|
| blues | **8** | 6 | 13 | 0 | 24 | 8 | 29 | 12 | 8% |
| classical | 0 | **97** | 1 | 0 | 2 | 0 | 0 | 0 | 97% |
| country | 0 | 1 | **35** | 0 | 0 | 26 | 36 | 2 | 35% |
| hiphop | 0 | 0 | 0 | **66** | 0 | 27 | 0 | 7 | 66% |
| jazz | 2 | 4 | 22 | 1 | **23** | 25 | 12 | 11 | 23% |
| pop | 0 | 1 | 11 | 1 | 0 | **69** | 13 | 5 | 69% |
| rock | 0 | 3 | 12 | 1 | 2 | 3 | **52** | 27 | 52% |

### 6.2 同一模型 v1 vs v2 的差异（同一矩阵口径）

| 真实 \ 预测 | blues | classical | country | hiphop | jazz | pop | rock | 其他 |
|---|---|---|---|---|---|---|---|---|
| blues (v1→v2) | 12→8 | 6→6 | 10→13 | 1→0 | 18→24 | 11→8 | 27→29 | 15→12 |
| country | 1→0 | 2→1 | 45→35 | 1→0 | 0→0 | 26→26 | 22→36 | 3→2 |
| hiphop | 0→0 | 3→0 | 1→0 | 53→66 | 0→0 | 27→27 | 6→0 | 10→7 |
| pop | 1→0 | 7→1 | 14→11 | 1→1 | 4→0 | 54→69 | 8→13 | 11→5 |
| rock | 0→0 | 8→3 | 20→12 | 2→1 | 4→2 | 3→3 | 44→52 | 19→27 |

读法：v2 在 hiphop（+13）、pop（+15）、rock（+8）上明显受益，但 country（−10）与 blues（−4）被更多地推向 rock。

### 6.3 各模型最主要的混淆对（v2，非对角、非「其他」）

| 模型 | 主要混淆（数量） |
|---|---|
| GTZAN·MERT-L12 | country→rock 36、blues→rock 29、hiphop→pop 27、country→pop 26、jazz→pop 25 |
| GTZAN·手工-SVM | jazz→pop 23、rock→country 21、pop→country 21、country→rock 21、jazz→blues 20 |
| GTZAN·手工-HGB | jazz→blues 60、country→blues 34、pop→country 28、rock→country 24 |
| FMA·MERT-L6-12 | country→pop 46、rock→pop 21、jazz→pop 21、blues→rock 20 |
| FMA·MERT-L12 | blues→rock 58、country→rock 56、pop→hiphop 23、pop→rock 19 |
| FMA·手工-SVM | jazz→pop 51、country→pop 47、blues→pop 31、rock→pop 26 |
| FMA·手工-HGB | country→pop 64、jazz→pop 41、rock→pop 27、blues→pop 27 |

### 图：7 个模型的混淆矩阵全貌

**图 6-1　7 个模型的混淆矩阵（v1）**

![v1 混淆矩阵网格](all_genres_testset_eval/v1/figures/f01_confusion_grid.png)

**图 6-2　7 个模型的混淆矩阵（v2）**

![v2 混淆矩阵网格](all_genres_testset_eval/v2/figures/f01_confusion_grid.png)

**读图要点**

- **布局**：2 行 4 列，7 个模型各占一格，第 8 格留空；每格标题写明该模型的 Top-1 与宏 F1(7)，可边看图边对照指标。
- **颜色按行归一化**（每行 7 个流派 +「其他」合计 100%），越深表示该行样本被判到该列的比例越高；**格内数字是原始曲目数**，所以每行数字之和恒为 100。数字看绝对量、颜色看相对比例，不要混用。
- **三个观察点**：对角线（亮格即判对）→ 同一行最亮的非对角格（主要误判去向）→ 最右列「其他」（输出的是测试集外的流派）。
- 以 GTZAN·MERT-L12（v2）为例：classical 行几乎只有对角线（97）；blues 行最亮的是 rock（29），其次 jazz（24）；rock 行有 27 首落到「其他」（被判成 metal / disco / reggae 一类）；hiphop 行有 27 首被判成 pop。
- **两个 FMA 手工子图**：blues / classical / country / jazz 四行几乎整行压在最右列，结构性问题一眼可见。FMA·手工-SVM 的 classical 行 v1 是 100 首全判「其他」，v2 也只有 99 首（另 1 首判 pop）——它不是「分不开」，而是标签空间里没有 classical 这一类。
- **「其他」列不是均匀溢出的**：7 类模型的「其他」主要来自 rock、blues、jazz 三行，与直觉一致——disco / metal / reggae 与这三类的音频特征最接近。
- 对比图 6-1 与 6-2：v2 后 GTZAN·MERT-L12 的 hiphop、pop 行对角线明显变亮，但 blues 行更暗、rock 行的「其他」格更亮；FMA 手工两图几乎不变，说明它们的瓶颈不在采样，而在标签空间。

---

### 6.4 为什么大量曲目被判成 Rock

先看数据。把每个模型的混淆矩阵按「rock」这一列求和，就得到它一共把多少首曲子判成 rock，以及其中多少首是真的：

| 模型（v2） | 判 rock | 其中真 rock | rock 精确率 | 误判来源：blues / country / jazz / pop |
|---|---:|---:|---:|---|
| GTZAN·MERT-L12 | 142 | 52 | 36.6% | 29 / 36 / 12 / 13 |
| GTZAN·手工-SVM | 71 | 30 | 42.3% | 8 / 21 / 7 / 5 |
| GTZAN·手工-HGB | 39 | 6 | 15.4% | 4 / 24 / 4 / 1 |
| FMA·MERT-L6-12 | 91 | 58 | 63.7% | 20 / 6 / 2 / 4 |
| FMA·MERT-L12 | **239** | 91 | **38.1%** | **58 / 56 / 15 / 19** |
| FMA·手工-SVM | 102 | 56 | 54.9% | 16 / 19 / 3 / 8 |
| FMA·手工-HGB | 85 | 56 | 65.9% | 13 / 7 / 2 / 7 |
| **合计** | **769** | 349 | 45.4% | **148 / 169 / 45 / 57** |

v1 的同口径合计是「判 rock 472 首、其中 229 首对、误判 243 首」，来源为 blues 118 / country 62 / jazz 22 / pop 33。

结论很清楚：**「被判成 rock」的曲子有 55% 是误判，而且最大来源是 country（169 首）和 blues（148 首），不是 pop**。原因有五条，按贡献从大到小：

1. **rock 是这 7 类里的「声学超集」**。rock 的定义性特征是电吉他、鼓组、强拍、4/4，而这套编制同样是电 blues、现代 country、流行摇滚化 pop 的常见编制。模型只有音色 / 频谱 / 节奏（102 维手工特征或 MERT 表征），没有音乐史与文化标签；当一首电 blues 或电吉他乡村歌曲的三秒切片被送进去，它在特征空间里就落在 rock 的核心里。这解释了为什么「误判进 rock」的最大两块恰好是 country 与 blues。
2. **训练标签体系把 rock 当成了「汇点」**。GTZAN 的 rock 与 metal、disco、reggae 相邻（这就是 GTZAN 系的「其他」列），FMA 16 类里 rock 与 pop 共享最多的样本特征。分类器学到的不是「摇滚是什么」，而是「在这批训练集里，失真吉他 + 强鼓组 + 男声高能量该归到哪一类」，答案往往就是 rock。
3. **v2 的高能量采样直接放大 rock 证据**。rock 的定义性段落就是副歌、吉他 solo，即高能量段；v2 把 45% 的权重压在「全曲最响的那一段」，等于给所有「有强副歌」的曲子都补了一份 rock 证据。数据吻合：判 rock 总数 472 → **769（+63%）**，其中判对的 229 → 349（+52%），而**误判成 rock 的 243 → 420（+73%）**，增速最快；country→rock 从 62 首涨到 **169 首**，是 v2 后增长最猛的一股流向（见图 6-2 与 8.3）。
4. **单标签 argmax 的「中庸胜出」效应**。rock 作为覆盖面最宽的类别，融合后的平均概率常常稳定在中间水平；当一首歌的其他证据比较分散时（例如 blues 一半像 jazz、一半像 country），rock 反而以「不高但稳定」的概率胜出。这解释了 rock 的典型形态——**高召回、低精确**：FMA·MERT-L12 的 rock 召回 91%、精确率只有 38%，也就是它每判 5 首 rock，不到 2 首是真的。
5. **反例证明这不是所有模型都这样**。GTZAN 系判 rock 反而很少（39–142 首，手工-HGB 只判 39 首、其中 6 首对），因为它的 rock 出口被 metal / disco / reggae（即「其他」列）抢走了；FMA 手工两个模型虽然判 rock 不少，但它们的「其他」占比 41–58%，rock 只是它们能输出的 3 个类之一。**所以「判 rock 多」是 FMA + MERT 这条 16 类路线的特征**，根源是它的 pop / blues / country 与 rock 边界最宽。

怎么看这件事：rock 的**高召回是优点**（91% 的真 rock 被找到），**低精确是代价**（大量 country / blues 被误收）。如果线上只需要「候选集」，这个偏向无害；如果要直接输出单一标签，就必须对 rock 设更高的概率阈值，或加一层 rock vs blues / country 的二阶段判别，而不是继续调采样。

---

## 7. 分流派召回率

### v1

| 流派 | GTZAN-MERT | GTZAN-SVM | GTZAN-HGB | FMA-L6-12 | FMA-L12 | FMA-SVM | FMA-HGB |
|---|---|---|---|---|---|---|---|
| Blues | 12% | 28% | **52%** | 0% | 1% | 0% | 0% |
| Classical | 96% | **99%** | 99% | 96% | 97% | — | — |
| Country | **45%** | 35% | 34% | 3% | 1% | — | — |
| Hip-Hop | 53% | 58% | 75% | **87%** | 84% | 75% | 81% |
| Jazz | **28%** | 15% | 2% | 19% | 15% | — | — |
| Pop | **54%** | 25% | 12% | 32% | 5% | 37% | 33% |
| Rock | 44% | 22% | 12% | 34% | **64%** | 27% | 26% |

### v2

| 流派 | GTZAN-MERT | GTZAN-SVM | GTZAN-HGB | FMA-L6-12 | FMA-L12 | FMA-SVM | FMA-HGB |
|---|---|---|---|---|---|---|---|
| Blues | 8% | 34% | **44%** | 2% | 1% | 0% | 0% |
| Classical | 97% | **100%** | 99% | 97% | 99% | — | — |
| Country | 35% | **44%** | 16% | 2% | 2% | — | — |
| Hip-Hop | 66% | 70% | 85% | **94%** | 91% | 78% | 87% |
| Jazz | **23%** | 16% | 1% | 20% | 10% | — | — |
| Pop | **69%** | 46% | 22% | 48% | 6% | 51% | 48% |
| Rock | 52% | 30% | 6% | 58% | **91%** | 56% | 56% |

> 「—」表示该模型的标签空间里没有这个类，不可能判对（不是判错）。

### 图：分流派召回率

**图 7-1　各流派召回率（v1）**

![v1 各流派召回率](all_genres_testset_eval/v1/figures/f02_per_genre_recall.png)

**图 7-2　各流派召回率（v2）**

![v2 各流派召回率](all_genres_testset_eval/v2/figures/f02_per_genre_recall.png)

**读图要点**

- 横轴 7 个流派，每个流派一组 7 根柱（一模型一根），纵轴为该流派被判对的百分比，虚线为 14.3% 随机基线。
- **配色**：蓝 = GTZAN（3 个模型，由深到浅：MERT-L12 → 手工-SVM → 手工-HGB），红 = FMA（4 个模型，同样由深到浅）。同色系表达「同族」，不同色号区族内不同模型，图例顺序与柱序一致。
- 两个读图陷阱：
  1. FMA 手工模型在 Blues / Classical / Country / Jazz 四组是**零高度**，含义是「标签空间缺这个类」，不是「判错成其余流派」。跨模型比较时应视作「不适用」而非「0 分」。
  2. 柱高只反映召回，不含精确率。Rock 组 FMA·MERT-L12 的 91% 是靠大量非 rock 判成 rock 换来的（rock 精确率仅 38%），必须结合第 6 节的混淆矩阵看。
- **流派之间的差异远大于模型之间的差异**：classical 组有能力的 5 根柱都在 96–100%，几乎齐平；blues 组 5 根柱在 1–44% 之间大幅拉开。换模型带来的增益有限，类别难度才是主导因素。
- **族内排序的看点**：GTZAN 三条蓝柱在 Hip-Hop 组逐级升高（66 → 70 → 85），说明 102 维手工特征里的节奏/打击类维度对 hiphop 特别有效；FMA 四条红柱在 Hip-Hop 组普遍更高（78–94%，只有 GTZAN·手工-HGB 的 85% 略高于 FMA·手工-SVM 的 78%），但在 Country 组 FMA·MERT 两柱只有 2%（GTZAN 为 16–44%），FMA 手工两条更是因缺类直接为 0。
- 图 7-1 与 7-2 的对照：Blues 组整体变矮最明显（HGB 52 → 44、MERT 12 → 8），Hip-Hop 组整体变高（FMA·MERT-L6-12 87 → 94），Rock 组红柱集体上扬（FMA·MERT-L12 64 → 91）。

**分流派结论**

1. **Classical 是唯一稳定可靠的类别**，7 类模型都 ≥96%。这类音频的谱特征（强谐波、低打击密度）与其他流派差异极大。
2. **Blues 是最难的**，最高只有 52%（v1）/ 44%（v2）。混淆去向分散在 rock、jazz、pop 三个方向，说明模型没有抓住 blues 的稳定特征（12 小节、shuffle 节奏在当前 3 s 切片粒度上不够可辨）。
3. **Hip-Hop 是 FMA 模型的强项**（87–94%），GTZAN 模型只有 53–85%。FMA 训练集里 Hip-Hop 占比更高、标签更纯。
4. **Rock 在 FMA·MERT-L12 上 v2 冲到 91%**，但代价是它把 239 首（34%）判成 rock，rock 精确率只有 38%——用「过度预测 rock」换召回。
5. **Country 与 Pop 互相纠缠**：v1 中 MERT-L12 有 26 首 country→pop、22 首 country→rock，pop 自身又只有 54% 召回。这三个流派共享相似的流行编曲与制作方式，是当前特征分辨力的上限。

---

## 8. 逐流派预测分布（7 流派 × 2 口径 = 14 张）

**通用读法**

- 横向堆叠条：每行一个模型，横轴为曲目数（该流派共 100 首），每个色块 = 被判成该流派的曲目数，灰色 = 「其他」。理想状态是代表本流派的那一色块占满 100。
- 颜色固定：Blues 蓝、Classical 橙、Country 绿、Hip-Hop 红、Jazz 紫、Pop 棕、Rock 粉、其他 灰。
- 与召回率的区别：召回率只看对角线（本流派色块有多长），分布图还能看到**误判集中流向哪个类**，以及「其他」兜底桶吞掉了多少。因此下面每个流派先看本流派色块长度，再看最长的那块是谁。

### 8.1 Blues（图 8-1 / 8-2）

**图 8-1　Blues 目录预测分布（v1）**

![blues v1 预测分布](blues_testset_eval/v1/figures/7class_pred_distribution.png)

**图 8-2　Blues 目录预测分布（v2）**

![blues v2 预测分布](blues_testset_eval/v2/figures/7class_pred_distribution.png)

- v1：GTZAN·手工-HGB 的 blues 色块最长（52 首），但其余 7 个模型几乎没有超过 30 的；GTZAN·MERT-L12 最长块是 rock（27），FMA·MERT-L12 有 49 首判 rock，FMA 手工两个模型的最长块是灰色「其他」（60 / 64）。
- v2：HGB 的 blues 块缩到 44；MERT-L12 的 rock 块增到 29、jazz 24；FMA·MERT-L12 有 58 首判 rock、blues 只剩 1 首——相当于把整个布鲁斯目录平移成摇滚；FMA 手工仍是「其他」53–58 + pop 27–31。
- 结论：blues 目录是「最长色块最不统一」的一组——8 个模型给出 4 种不同的主要去向（blues / rock / 其他 / pop），说明模型之间没有共识，这一类的可学习性本身存疑。

### 8.2 Classical（图 8-3 / 8-4）

**图 8-3　Classical 目录预测分布（v1）**

![classical v1 预测分布](classical_testset_eval/v1/figures/7class_pred_distribution.png)

**图 8-4　Classical 目录预测分布（v2）**

![classical v2 预测分布](classical_testset_eval/v2/figures/7class_pred_distribution.png)

- 这是最「干净」的两张图：7 类模型的条带几乎只有 classical + 少量其他/jazz，杂色极少（MERT-L12 v1 为 96 首直接判对，v2 为 97）。
- FMA 手工两个模型是整条灰色（v1 100 / 100，v2 99 / 100）。这两条灰带是报告里最直接的「标签空间缺失」证据：不是判错成别的流派，而是根本没有 classical 这个出口。
- v1 → v2 几乎无变化（SVM 99 → 100），说明这一类的判断不依赖采到哪个片段——只要有一个稳定谐波段就够。

### 8.3 Country（图 8-5 / 8-6）

**图 8-5　Country 目录预测分布（v1）**

![country v1 预测分布](country_testset_eval/v1/figures/7class_pred_distribution.png)

**图 8-6　Country 目录预测分布（v2）**

![country v2 预测分布](country_testset_eval/v2/figures/7class_pred_distribution.png)

- v1：GTZAN·MERT-L12 的 country 块 45，但其后紧接 pop 26 + rock 22，属于「最长但不纯」；GTZAN·手工-HGB 是 country 34 与 blues 33 几乎对半；FMA·MERT 两个模型有 64–65 首进「其他」；FMA 手工则是「其他」57/56 + pop 30/32。
- v2：MERT-L12 的 country 35 与 rock 36 几乎对半（rock 反超）；HGB 的 country 从 34 掉到 16，最长块变成 blues 34；FMA·MERT-L6-12 最长块从「其他」变成 pop 46；FMA 手工的 pop 块升到 47 / 64。
- 结论：country 是 v2 受损最明显的一类，且「流向」随模型不同（GTZAN 往 rock / blues 走，FMA 往 pop 走）。这与 6.3 中「country→pop / country→rock」的两大混淆对一致。

### 8.4 Hip-Hop（图 8-7 / 8-8）

**图 8-7　Hip-Hop 目录预测分布（v1）**

![hiphop v1 预测分布](hiphop_testset_eval/v1/figures/7class_pred_distribution.png)

**图 8-8　Hip-Hop 目录预测分布（v2）**

![hiphop v2 预测分布](hiphop_testset_eval/v2/figures/7class_pred_distribution.png)

- 这是唯一一组「红柱越走越长、杂色越来越少」的图：v1 中 FMA·MERT-L6-12 已到 87，v2 进一步升到 94；FMA·MERT-L12 84 → 91，GTZAN·手工-HGB 75 → 85。
- GTZAN·MERT-L12 是例外：它在 v1 和 v2 都有恰好 **27 首判成 pop**，自己的 hiphop 块只从 53 增到 66。两次采样位置完全不同却错得一样，说明这 27 首的误判来自音色/制作层面的相似，而不是「切到了错误的段落」。
- 结论：hiphop 的特征（强低频鼓组 + 说唱人声密度）对 3 s 切片足够显著，是 v2 收益最稳定的一类。

### 8.5 Jazz（图 8-9 / 8-10）

**图 8-9　Jazz 目录预测分布（v1）**

![jazz v1 预测分布](jazz_testset_eval/v1/figures/7class_pred_distribution.png)

**图 8-10　Jazz 目录预测分布（v2）**

![jazz v2 预测分布](jazz_testset_eval/v2/figures/7class_pred_distribution.png)

- jazz 是「分流最分散」的一组：v1 中 GTZAN·MERT-L12 的 jazz 28 与 pop 27 几乎并列，SVM 的最长块是 blues 25（jazz 只有 15），HGB 更是把 57 首判成 blues、jazz 仅剩 2。
- FMA 一侧以「其他」为主（MERT 49 / 57，手工 71 / 69），其余判成 pop——说明 FMA 系列对 jazz 缺乏可用的出口。
- v2 中 GTZAN·MERT-L12 的 jazz 23 被 pop 25 反超，HGB 变本加厉（blues 60、jazz 1）。
- 结论：jazz 与 blues 在「手工特征 + HGB」这条线上被系统性混淆（60 首 / 57 首流向 blues），这与两种音乐共享的即兴、摇摆节奏和原声器乐编制一致；同时 jazz 与 pop 的混淆在 MERT 线路上更突出。

### 8.6 Pop（图 8-11 / 8-12）

**图 8-11　Pop 目录预测分布（v1）**

![pop v1 预测分布](pop_testset_eval/v1/figures/7class_pred_distribution.png)

**图 8-12　Pop 目录预测分布（v2）**

![pop v2 预测分布](pop_testset_eval/v2/figures/7class_pred_distribution.png)

- v1：只有 GTZAN·MERT-L12 的 pop 块过半（54），GTZAN·手工-SVM 的 pop 只有 25 且被 country 16 / blues 16 / classical 14 切成碎片，HGB 最长块是 blues 37（pop 仅 12）；FMA·MERT-L12 有 68 首进「其他」，FMA 手工是「其他」49/53 + pop 37/33。
- v2：MERT-L12 的 pop 69、SVM 的 pop 46，是本报告中「单模型单流派」增幅最大的两处（54 → 69、25 → 46）；FMA·MERT-L6-12 也升到 48；FMA·MERT-L12 仍是「其他」52 + hiphop 23；FMA 手工 pop 51/48。
- 结论：pop 目录的收益主要来自 embedding 模型，且非常依赖采样位置（同一模型 v1 / v2 差 15 首），说明 pop 的判别信息集中在结构化的主歌-副歌段落里，恰好被 v2 的结构采样捕捉到。

### 8.7 Rock（图 8-13 / 8-14）

**图 8-13　Rock 目录预测分布（v1）**

![rock v1 预测分布](rock_testset_eval/v1/figures/7class_pred_distribution.png)

**图 8-14　Rock 目录预测分布（v2）**

![rock v2 预测分布](rock_testset_eval/v2/figures/7class_pred_distribution.png)

- v1：FMA·MERT-L12 的 rock 块 64 最长；GTZAN·MERT-L12 是 44 但后面跟着 country 20 +「其他」19；GTZAN 手工两个模型的最长块是 country（26 / 36），rock 只有 22 / 12；FMA 手工是「其他」46/51 + rock 27/26 + pop 25/21 三分天下。
- v2：FMA·MERT-L12 的 rock 块变成近乎纯色（91），但同一模型在 country 目录也判了 56 首 rock，属「过度预测」；GTZAN·MERT-L12 升到 52，但「其他」块涨到 27；GTZAN·手工-HGB 反而退化（rock 12 → 6，「其他」涨到 58），与它 Top-1 的 −1.9 对应。
- 结论：rock 是「模型间分歧最大」的一类——红柱（FMA）与蓝柱（GTZAN）在 v2 后差距被拉大到 91% vs 52%；同时它也是「其他」列的主要来源之一（GTZAN 把 27 首判成 metal / disco / reggae 一类）。

---

## 9. 模型族差异

| 族 | 训练来源 / 特征 | 标签空间 | 表现 | 主要问题 |
|---|---|---|---|---|
| GTZAN·MERT-L12（1 个） | GTZAN / MERT 末层 768 维 | 10 类 | 最强（47–50%） | disco / metal / reggae 吞掉 9–19% |
| GTZAN·手工（2 个） | GTZAN / 102 维手工特征 | 10 类 | 中上（40–49%） | hiphop 偏强（58–85%，HGB 最高），但 HGB 的 jazz 只剩 1–2%（SVM 15–16%） |
| FMA·MERT（2 个） | FMA / MERT 768 或 5376 维 | 16 类 | 中（38–46%） | 25–39% 预测落到「其他」（Soul-RnB / Electronic / Folk…） |
| FMA·手工（2 个） | FMA / 102 维手工特征 | 8 类 | 最低（20–27%） | **缺 4 个测试流派**，41–58% 落到「其他」，结构上封顶 |

由此得出两个判断：

1. **「能不能判」首先取决于标签空间**。FMA 手工模型不是「判错了」，而是「根本没学过 blues / classical / country / jazz」。任何跨数据集比较都必须先对齐标签空间，否则宏 F1 没有可比性。
2. **在同一标签空间内，embedding 优于手工特征**（GTZAN 组 47.4% vs 40.3–40.9%；FMA 组 38.1–38.7% vs 19.9–20.0%）。但手工特征在 hiphop 上个别反超，说明节奏/打击类特征仍有价值。

---

## 10. v1 → v2 的变化

| 模型 | Top-1 | Δ | Top-3 | Δ | 宏F1(7) | Δ |
|---|---|---|---|---|---|---|
| GTZAN·MERT-L12 | 47.4 → 50.0% | **+2.6** | 74.3 → 78.0% | +3.7 | 47.8 → 49.6% | +1.8 |
| GTZAN·手工-SVM | 40.3 → 48.6% | **+8.3** | 69.9 → 76.6% | +6.7 | 40.6 → 50.5% | +10.0 |
| GTZAN·手工-HGB | 40.9 → 39.0% | **−1.9** | 63.3 → 67.6% | +4.3 | 37.7 → 38.7% | +1.1 |
| FMA·MERT-L6-12 | 38.7 → 45.9% | **+7.2** | 57.1 → 64.6% | +7.5 | 40.2 → 44.9% | +4.7 |
| FMA·MERT-L12 | 38.1 → 42.9% | **+4.7** | 52.4 → 60.1% | +7.7 | 36.5 → 37.6% | +1.1 |
| FMA·手工-SVM | 19.9 → 26.4% | **+6.6** | 31.6 → 38.9% | +7.3 | 20.0 → 23.9% | +4.0 |
| FMA·手工-HGB | 20.0 → 27.3% | **+7.3** | 32.0 → 40.3% | +8.3 | 20.1 → 25.1% | +5.0 |

**图 10-1　v1 与 v2 对比**

![v1 vs v2：整体准确率与分流派召回率变化](all_genres_testset_eval/compare/figures/f01_v1_vs_v2.png)

**读图要点**

- 左图：每个模型两根柱，灰 = v1、蓝 = v2，柱顶标注差值（绿正红负，单位 pt）。7 个模型里 6 涨 1 跌，最大增益是 GTZAN·手工-SVM 的 +8.3，唯一负值是 GTZAN·手工-HGB 的 −1.9。
- 右图：取 v2 下 Top-1 最高的模型（GTZAN·MERT-L12），画它 7 个流派的召回率变化（v2 − v1）。增益是 Pop +15、Hip-Hop +13、Rock +8、Classical +1；损失是 Country −10、Jazz −5、Blues −4。
- 两图必须合看：整体 +2.6 pt 正是「Pop / Hip-Hop / Rock 的增益」抵掉「Country / Jazz / Blues 的损失」后的净值。它指向一个机制解释——v2 把采样权重压到高能量段，对以强副歌、强节拍为特征的 pop / hiphop / rock 有效；而 blues / jazz / country 的能量分布平坦、区分靠即兴与音色，偏向高能量段的采样反而丢掉了判别信息。
- 补充判断：
  - **7 个模型里 6 个 Top-1 上升，Top-3 全部上升**，v2 的收益在「Top-3 命中」上最稳定（+3.7 ~ +8.3 pt）。
  - **收益最大的不是最强模型**：GTZAN·手工-SVM 拿到 +8.3，MERT-L12 只有 +2.6。可理解为 MERT 只看前 30 秒已能抓到不少信息，结构采样增量有限；手工特征更依赖「采到什么样的片段」，换采样策略收益更大。
  - **唯一的 Top-1 退步 GTZAN·手工-HGB（−1.9）**，其 Top-3 上升 4.3、宏 F1 上升 1.1，属于「把部分正确样本挪到 top-2/3」，不是整体退化。

---

## 11. 单类 rock 评测：v2 采样协议的迭代证据

> **口径提醒（先看这一句）**：本节是**单类**评测——100 首全部是 rock，指标是「被判为 rock 的比例」（等价于 rock 召回率），没有 precision / macro-F1，样本只有 100 首（Wilson 95% 区间约 ±9 pt）。因此它的百分比**不能**与第 5–8 节的 7 类指标直接比大小；它回答的是另外两个问题：**（a）v2 的采样协议为什么这样设计；（b）v2.1a / v2.1b 为什么没有进入默认路径。**
> 四个版本的完整叙述分别在 `rock_testset_eval\{v1,v2,v2_1a,v2_1b}\report.md`，本节把 21 张图全部嵌入，并在每张图下给出与本报告 7 类结论的对应关系。

### 11.1 v1 基准：只读前 30 秒会错到什么程度

v1 口径与第 3 节相同（前 30 秒 → 10 片等权），同一批 100 首。它是 7 类全测之前的第一版证据，也是「前奏偏差」这个结论的来源。

**图 11-1　Top-1 / Top-3 与各自的随机基线（v1）**

![v1 准确率](rock_testset_eval/v1/figures/f01_accuracy.png)

- FMA·MERT-L12 的 Top-1 是 **64%**，Top-3 83%；GTZAN·手工-HGB 只有 **12%**，红色短线是它自己的随机基线 10%（GTZAN 10 类），几乎没跑赢。
- 「不同模型随机基线不同」这一点很重要：FMA 手工是 8 类（12.5%）、FMA 16 类是 6.25%。这与第 4.1 节的标签空间表是同一件事——**比较前必须先看标签空间**。

**图 11-2　Top-1 预测类别分布（v1）**

![v1 预测分布](rock_testset_eval/v1/figures/f02_pred_distribution.png)

- FMA 系的误判几乎全部滑向 **Folk**（L6-12 26 首、L12 17 首）：测试集里有大量钢琴/木吉他开场的摇滚抒情曲，前 30 秒的配器与民谣高度重合。
- GTZAN 系滑向 **Country（20 首）与 Metal（11 首）**：它的 rock 边界靠电吉他失真与鼓组密度，柔的判乡村、猛的判金属。这条「错到哪里去由类别体系决定」的规律，在第 8.3 / 8.7 节的 7 类分布图里同样成立（GTZAN 把 27 首 rock 判成 metal / disco / reggae 一类的「其他」）。

**图 11-3　P(Rock) 的概率分布（v1）**

![v1 P(Rock) 箱线图](rock_testset_eval/v1/figures/f03_p_rock_box.png)

- FMA·MERT-L12 的中位数最高（35.1%）；GTZAN·手工-HGB 的中位数只有 **3.3%**，是系统性压分而不是随机噪声。
- 结合第 8 节看：这解释了为什么在 7 类场景下 GTZAN·手工-HGB 的 rock 召回也只有 6–12%——它的问题是「量纲」，换采样策略也救不回来。

**图 11-4　逐曲命中矩阵（v1）**

![v1 逐曲命中热图](rock_testset_eval/v1/figures/f04_hit_heatmap.png)

- 按命中数排序后明显分层：左侧约 1/4 曲目没有任何模型判对，右侧极少数曲目 7 个模型全对。
- 错误**集中在特定子类**（钢琴/原声前奏、合成器/实验前奏），不是随机分散——这正是后续 v2 的改进靶点。

**图 11-5　置信度 vs 准确率（v1）**

![v1 置信度与准确率](rock_testset_eval/v1/figures/f05_conf_vs_acc.png)

- FMA 系模型贴近对角线（置信度≈准确率），校准可用；**GTZAN·手工-HGB 是「自信但错」**：平均置信度 56.6%、准确率 12%，且错判样本的置信度（58.3%）高于判对样本（44.4%）。
- 这条结论对第 16 节建议有直接影响：**不能用统一置信度阈值过滤 GTZAN 手工模型的结果**。

**图 11-6　跨模型一致性（v1）**

![v1 跨模型一致性](rock_testset_eval/v1/figures/f06_model_agreement.png)

- 25 首被 7 个模型全部判错、15 首只被 1 个模型判对，全对只有 1 首——呈「两端重、中间轻」的 U 形。
- 两强对照：都对 35 首、只有 FMA 对 29 首、只有 GTZAN 对 9 首、都错 27 首，FMA 净胜 +20 首。这与第 10 节「FMA 的 v2 增益不如 GTZAN 手工大」并不矛盾：**FMA 的起点高，GTZAN 手工的可提升空间大**。

**图 11-7　推理耗时（v1）**

![v1 计时](rock_testset_eval/v1/figures/f07_timing.png)

- 100 首 × 7 模型 × 3 种特征共 **53.7 s**，单首 0.535 s；特征是成本主体（0.444 s，83%），其中两次 MERT 前向 0.27 s、手工特征 0.174 s。
- 耗时分布极窄（P90/均值 = 1.06）：成本由「固定 30 秒 × 10 片」决定，与歌曲长度无关。这就是 v1 的延迟优势，也是它准确率吃亏的原因。第 12 节的 7 类 700 首 v1 用 402 s（0.575 s/首），与这里的 0.535 s/首一致。

### 11.2 v2：结构采样把 64% 拉到 91%

**图 11-8　v1 → v2 准确率对比**

![v2 v1 对比准确率](rock_testset_eval/v2/figures/f01_v1_vs_v2_accuracy.png)

- 7 个模型里 **6 涨 1 跌**：FMA·MERT-L12 **64% → 91%（+27 pt）**、Top-3 83% → **99%**；唯一退化是 GTZAN·手工-HGB（12% → 6%）。
- 两套实验可以互相校验：同一批 100 首 rock 在第 7 节的 7 类评测里，FMA·MERT-L12 的 rock 召回同样正好是 **64% → 91%**（GTZAN·手工-HGB 是 12% → 6%），说明单类结论能直接迁移到 7 类场景的 rock 列。
- 与第 10 节的 7 类对比图（图 10-1）并列看：单类场景下 v2 的增益是 +27 pt，7 类混合场景下同样的协议只带来 +2.6 pt。**差额不是协议失效，而是被 country / jazz / blues 的损失抵消了**（图 10-1 右图）。

**图 11-9　逐曲翻转（v2 vs v1）**

![v2 逐曲翻转](rock_testset_eval/v2/figures/f02_label_flips.png)

- FMA·MERT-L12 是**单向改善**：28 首错→对、仅 1 首对→错；GTZAN 系是双向拉锯（23/15、20/12），净收益只有 8 pt。
- GTZAN·手工-HGB 只救回 5 首却破坏 11 首，与它在 7 类里 Top-1 −1.9 的退步（第 10 节表）是同一现象。

**图 11-10　P(Rock) 的迁移（v2 vs v1）**

![v2 P(Rock) 迁移](rock_testset_eval/v2/figures/f03_p_rock_shift.png)

- 所有模型的 P(Rock) 都上升：FMA·MERT-L12 中位数 0.351 → **0.608**；FMA 手工涨幅最大（SVM 0.118 → 0.381、HGB 0.091 → 0.340），此前「系统性压分」被采样策略缓解。
- 只有 GTZAN·手工-HGB 均值下降（11.8% → 10.6%），同时置信度上升——「更自信、更错」。

**图 11-11　采样行为（v2）**

![v2 采样行为](rock_testset_eval/v2/figures/f05_sampling_behaviour.png)

- 每首切片 6–12 片（均值 **10.64**，v1 恒为 10），结构段落均值 18.1，**0 首回退**到 v1。
- 以 Hotel California 为例：高能量段落在 337.7–350.5 s 的尾奏吉他 solo、中能量段在 96.8–115.9 s、首段是 0–11.5 s 的木吉他前奏，权重 0.45 / 0.35 / 0.20。v1 中 7 个模型全判错、v2 下 FMA·MERT-L12 以 0.613 判对——这就是「离开前奏」带来的直接收益。

**图 11-12　置信度变化（v2 vs v1）**

![v2 置信度变化](rock_testset_eval/v2/figures/f06_confidence_shift.png)

- 强模型的置信度上升与准确率上升同步，说明不是「更自信的假象」；段间一致性 agreement 在 FMA·MERT-L12 上是 **0.844**（83% 曲目三段一致）。
- 但 agreement 不能单独当置信度：GTZAN·手工-HGB 的 agreement（0.693）与 FMA·MERT-L6-12（0.671）相当，准确率却差 10 倍——它三段「一致地判成 Metal」。

**图 11-13　计时（v2 vs v1）**

![v2 计时](rock_testset_eval/v2/figures/f04_timing.png)

- 批量 100 首 53.7 s → **592.0 s（11.0×）**，单首 5.918 s；其中结构分析 1.911 s（32%），其余主要是每个模型各自再解码一遍整曲。
- 单模型在线成本 **2.42–2.58 s/首**，是 v1（0.14–0.21 s）的 11–18 倍。第 12 节 7 类 700 首 v2 花了 1212 s（0.58 首/s，4 进程），与此量级一致。

### 11.3 v2.1a：把切片摊到同簇多段，收益与损失互相抵消

**图 11-14　v1 / v2 / v2.1a 三方准确率**

![v2.1a 三方准确率](rock_testset_eval/v2_1a/figures/f01_three_way_accuracy.png)

- 7 模型平均 Top-1 49.86% → **50.00%（+0.14 pt）**，但 **Top-3 81.57% → 77.86%（−3.7 pt）**。Top-1 几乎不动、Top-3 明确变差，是「证据被摊薄」的典型信号。
- 最强模型完全不动（91% / 99%），变化只落在本来就弱或差一点的模型上。

**图 11-15　逐曲翻转（v2.1a vs v2）**

![v2.1a 逐曲翻转](rock_testset_eval/v2_1a/figures/f02_label_flips.png)

- 与 v2 相对 v1 的「28 进 1 出」不同，这里是典型的**大进大出**：FMA·MERT-L6-12 9 进 6 出、GTZAN·手工-SVM 5 进 8 出，最强模型也有 3 进 3 出。
- 它救回了 Imagine / No Surprises 这类「段落间差异小、单窗口代表性不足」的曲目，也弄丢了 Dream On / Layla 这类「高能量簇只出现一两次」的曲目。

**图 11-16　采样行为（v2.1a）**

![v2.1a 采样行为](rock_testset_eval/v2_1a/figures/f03_sampling_behaviour.png)

- 切片 10.64 → **11.63**（+9.3%），采样位置 3 → **6.99**（2–10），agreement 0.687 → 0.702，0 回退。
- 按位置数分桶：8–10 个位置的 41 首是唯一稳定为正的子集（+0.146 命中/首），4–7 个位置的 58 首反而是负的——**位置多不等于证据强**。

**图 11-17　计时（v2.1a）**

![v2.1a 计时](rock_testset_eval/v2_1a/figures/f04_timing.png)

- 622.8 s（单首 6.226 s，+5.2%），单模型在线 +0.13 ~ +0.16 s。成本不构成选择依据，**是否采用只能由效果决定，而效果基本持平**。

### 11.4 v2.1b：只摊中能量组，保住了强证据也丢掉了收益

**图 11-18　v1 / v2 / v2.1a / v2.1b 四方准确率**

![v2.1b 四方准确率](rock_testset_eval/v2_1b/figures/f01_four_way_accuracy.png)

- 平均 Top-1：v2 **49.86** → v2.1a 50.00 → v2.1b **49.14**；Top-3：**81.57** → 77.86 → 80.14。
- 高能量组还原成 v2 的连续窗口后，Top-3 从 77.86 回升到 80.14（强证据保住了），但 Top-1 没有回到 v2——说明**没有可复现的正收益**。

**图 11-19　逐曲翻转（v2.1b vs v2 / vs v2.1a）**

![v2.1b 逐曲翻转](rock_testset_eval/v2_1b/figures/f02_label_flips.png)

- 相对 v2 是 13 升 / 72 持平 / 15 降，净 **−5/700** 次推理；GTZAN·MERT-L12 是 3 进 7 出（−4 pt），是唯一的显著负项。
- 关键证据：v2.1a 救回的 No Surprises / Peg 在 v2.1b 下重新变成 7 模型全错，而这两首正是靠**高能量组**多段采样才被判对的——**v2.1a 的收益来自高能量组跨段，不是中能量组**。

**图 11-20　采样行为（v2.1b）**

![v2.1b 采样行为](rock_testset_eval/v2_1b/figures/f03_sampling_behaviour.png)

- 切片 10.64 → **10.84**（+0.20）、采样位置 3 → **4.66**（上限 6）、agreement 0.6885（三者最低），0 回退。
- 高能量组的片数分布与 v2 逐格相同（2:4 / 3:24 / 4:29 / 5:43），实现层面确实做到了「只改中能量组」；中能量组只占 0.35 权重，摊开后拉低的是整体一致性而不是准确率。

**图 11-21　计时（v2.1b）**

![v2.1b 计时](rock_testset_eval/v2_1b/figures/f04_timing.png)

- 612.6 s（单首 6.124 s，+3.5%），介于 v2 与 v2.1a 之间；单模型在线 +0.08 ~ +0.12 s。

### 11.5 这 21 张图对 7 类结论的三点支撑

1. **v2 的机制被大样本验证了**：单类场景 64% → 91%、Top-3 99%、28:1 的单向改善，说明「离开前 30 秒、去高能量段」确实是有效的。7 类里 v2 只 +2.6 pt，是因为 country（−10）、jazz（−5）、blues（−4）的损失抵掉了 pop / hiphop / rock 的增益（图 10-1），**不是机制不成立，而是混合任务里「高能量采样」并非对所有流派都友好**。
2. **采样位置这一维度已经接近边际**：v2.1a / v2.1b 的 7 模型平均 Top-1 变化只有 +0.14 / −0.72 pt（单模型最大 ±4 pt，仍在 ±9 pt 置信区间内），且 Top-3 都低于 v2。因此本报告第 3 节描述的 v2 保持「三段各一个连续窗口」不再改动，是有实验依据的。
3. **代价是明确的**：v2 单模型在线 2.4 s（v1 的 11–18 倍），与第 12 节的 7 类耗时账一致。7 类场景里 v2 的额外 810 s 基本就花在这 700 次结构分析与重复解码上。

---

## 12. 耗时

| 口径 | 总耗时 | 吞吐 | 说明 |
|---|---|---|---|
| v1（串行） | 402 s | 1.74 首/s（0.575 s/首） | 特征提取：MERT 末层 0.139 s、L6-12 0.140 s、手工 0.190 s（每首均值） |
| v2（`--workers 4`） | 1212 s | 0.58 首/s | 结构分析均值 1.83 s/首；单进程墙钟 6.68 s/首是 4 进程共抢一张 GPU 的结果 |

v2 的 `--workers 4` 在当前 8 GB 显存下已接近上限（`nvidia-smi` 显示 7765/8188 MiB、GPU 利用率 100%），再增加 worker 会开始显存换页，不建议。

---

## 13. 局限与风险

1. **标签空间不对齐**：8 类 FMA 手工模型的成绩不可与 7 类模型直接比较，请同时参考 `macro_f1_covered`。
2. **「其他」是个混合桶**：把 disco / metal / reggae / Soul-RnB 等合并成一个桶，掩盖了模型真正的误判方向。如果需要更细的分析，应把这几个类别单独成列。
3. **测试集与训练集可能存在同源重叠**：GTZAN 与 FMA 都是公开数据集，自建测试集里的经典曲目（如 Nirvana、Pink Floyd、Queen）很可能出现在训练集中，Top-1 47–50% 可能偏乐观。
4. **单曲重复**：`Chuck Berry - Johnny B. Goode` 同时计入 blues 与 rock。
5. **类别定义本身模糊**：country / pop / rock 在现代制作下边界不清，这是精度的天然上限，不完全是模型问题。
6. **v2 的耗时不可与 v1 直接相减**：v2 的数字包含多进程争用，衡量「单模型在线成本」应看 `predict_v2_fast` 的单首耗时（约 1.7–2.2 s）。

---

## 14. 产物清单

### 逐流派（每个流派一套，共 7×2 = 14 个目录）

`selfmade_testset_eval\<genre>_testset_eval\{v1,v2}\`

| 文件 | 内容 |
|---|---|
| `7class_predictions_long.csv` | 该流派 100 首 × 7 模型 = 700 行明细（top1 / pred_canon / p_top1 / top3 / 命中标记 / 切片数 / 耗时） |
| `7class_per_song.csv` | 同一批数据的宽表（每首歌一行，7 个模型的 top1 + 是否命中） |
| `7class_summary.json` | 该流派的各模型指标 + 预测分布 |
| `figures\7class_pred_distribution.png` | 该流派被 7 个模型分别判到了哪些类（第 8 节的 14 张图） |

### 全局

`selfmade_testset_eval\all_genres_testset_eval\{v1,v2}\`

| 文件 | 内容 |
|---|---|
| `summary.json` | 各模型 Top-1 / Top-3 / 宏 F1 / 分流派 P-R-F1 / **7×8 混淆矩阵** / 失败列表 / 耗时 |
| `predictions_long.csv` | 700 首 × 7 模型的全部底表 |
| `per_song.csv` | 700 首宽表 |
| `confusion_<model>.csv` | 每个模型独立的混淆矩阵（7 行 × 8 列） |
| `figures\f01_confusion_grid.png` | 7 个模型的混淆矩阵（行归一化，格内标原始计数）→ 图 6-1 / 6-2 |
| `figures\f02_per_genre_recall.png` | 7 流派 × 7 模型召回率分组柱 → 图 7-1 / 7-2 |
| `figures\f03_accuracy.png` | Top-1 / Top-3 / 宏 F1 对比 + 随机基线 → 图 5-1 / 5-2 |
| `figures\f04_model_scores.png` | 每个模型的准确率 / 宏精确率 / 宏召回率 / 宏 F1 → 图 5-3 / 5-4 |

### 口径对比

`selfmade_testset_eval\all_genres_testset_eval\compare\`

| 文件 | 内容 |
|---|---|
| `summary.json` | 每个模型的 acc / top3 / mf1 的 v1、v2 与差值（pt），以及分流派召回率差值 |
| `figures\f01_v1_vs_v2.png` | 左：7 模型 Top-1 v1 vs v2；右：最佳模型的分流派召回率变化 → 图 10-1 |

### 单类 rock 历史实验（第 11 节的 21 张图）

`rock_testset_eval\{v1,v2,v2_1a,v2_1b}\figures\`

| 目录 | 图 | 内容 |
|---|---|---|
| `v1` | f01–f07（7 张） | 准确率 / 预测分布 / P(Rock) 箱线 / 逐曲命中 / 置信度-准确率 / 跨模型一致性 / 计时 |
| `v2` | f01–f06（6 张） | v1-v2 准确率 / 逐曲翻转 / P(Rock) 迁移 / 计时 / 采样行为 / 置信度变化 |
| `v2_1a` | f01–f04（4 张） | 三方准确率 / 逐曲翻转 / 采样行为 / 计时 |
| `v2_1b` | f01–f04（4 张） | 四方准确率 / 逐曲翻转 / 采样行为 / 计时 |

这 21 张图已全部嵌入第 11 节，并在每张图下给出读图要点与它对 7 类结论的支撑；各目录的完整叙述见同目录 `report.md`。

---

## 15. 复现

```powershell
# 全量（v1 约 7 分钟；v2 约 20 分钟）
& .\.venv\Scripts\python.exe -u selfmade_testset_eval\run_eval_7class.py --protocol both --workers 4

# 只跑 v1
& .\.venv\Scripts\python.exe -u selfmade_testset_eval\run_eval_7class.py --protocol v1

# 调试：每流派只取前 3 首
& .\.venv\Scripts\python.exe -u selfmade_testset_eval\run_eval_7class.py --protocol both --limit 3 --workers 1

# 只重画图（需已有 summary.json）
& .\.venv\Scripts\python.exe -u selfmade_testset_eval\run_eval_7class.py --figures-only
```

其他参数：`--genres pop,rock` 只跑指定流派；`--workers N` 控制 v2 进程数。

---

## 16. 建议

1. **对外只报 GTZAN·MERT-L12 + v2**（50.0% / 78.0%），并在同标签空间内比较；8 类 FMA 手工模型作为「特征路线」的对照，不作为最终方案。
2. **优先解决 country / pop / rock 三角混淆**：这三类互相吞噬了约 1/3 的样本（见 8.3 / 8.6 / 8.7），是提升 Top-1 的最大空间；相较之下 blues 已知难，投入产出比低。
3. **若要继续压「其他」列**：把 disco / metal / reggae / Soul-RnB / Electronic / Folk 单独成列统计，才能判断是「模型学错了」还是「测试集定义与训练集不一致」。
4. **v2 在 country / blues 上的退步值得单独调试**：可尝试对低能量段（结构分析中能量最低的段）追加一个小权重窗口，补偿 v2 过度偏向高能量副歌的倾向。
5. **jazz / blues 的手工特征路线需要重新审视**：HGB 把 57–60 首 jazz 判成 blues（见 8.5），说明现有 102 维特征里缺少区分这两者的维度（如 swing 比例、和声复杂度），而不是采样问题。
