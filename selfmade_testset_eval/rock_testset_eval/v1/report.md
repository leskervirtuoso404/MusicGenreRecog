# 自建摇滚测试集上的模型性能分析

> 测试集：`D:\Desktop\program\ncmWS\genre_testset`（100 首，全部为 Rock）
> 评测对象：本仓库已训练的 7 个分类器（GTZAN 来源 3 个、FMA 来源 4 个）
> 推理协议：与线上 `predict` 完全一致的 v1 口径（前 30 秒 → 10 个 3 秒切片 → 概率平均）
> 执行时间：2026-11-26 ｜ 全量总耗时：**53.7 秒** ｜ 单首平均 **0.535 秒**（NVIDIA RTX 4070 Laptop，CUDA）
> 同级 `v2/` 目录下的报告是同一批 100 首在「结构感知加权采样（v2）」下的多层面（准确率 / 采样 / 计时 / 分类体系 / 误差）对比报告

---

## 1. 数据与任务

| 项目 | 内容 |
|---|---|
| 音频目录 | `genre_testset\dataset\rock\*.mp3`，100 个文件 |
| 标注表 | `genre_testset\data\testset_rock.csv`，字段含歌曲名称、歌手、总时长、语种、数据来源 |
| 元数据匹配 | 100 / 100 全部匹配成功（按歌名归一化 + 歌手消歧） |
| 真实类别 | 全部为 **Rock**（单类测试集） |
| 语种 | 英语 100 首 |
| 数据来源 | `given_playlist` 84 首 + `fallback_playlist:722234258` 16 首 |
| 曲目风格 | 1960s–2010s 经典摇滚/硬摇滚/摇滚抒情曲（Beatles、Queen、Pink Floyd、Led Zeppelin、Guns N' Roses 等） |

由于测试集只有单一真实类别，本报告把「准确率」定义为 **Top-1 判为 Rock 的比例**（等价于 Rock 类的召回率）。precision 与 macro-F1 在单类标签下无定义，因此不报告；补充 Top-3 命中率、P(Rock) 均值与随机基线倍数（lift）作为辅助指标。

---

## 2. 评测协议

1. 解码每首歌的**前 30 秒**（`audio.clip_seconds = 30`），与训练阶段完全一致；
2. 非重叠切成 10 个 **3 秒**切片；
3. 每条路线提取对应特征：
   - 手工特征：`librosa` 帧级 102 维 → 每片 mean+std → 204 维；
   - MERT 末层：768 维（24 kHz）；
   - MERT L6-12：第 6–12 层拼接 5376 维；
4. 逐片 `predict_proba` → **按曲目算术平均** → `argmax`；
5. 与真实标签 `rock` 比对（GTZAN 标签为小写 `rock`，FMA 为 `Rock`，比对时统一大小写）。

> 之所以不在此处启用 `predict_v2`（结构加权）：本报告的目标是**横向比较训练来源（GTZAN vs FMA）**，必须固定推理口径，否则模型差异与采样差异会混在一起。v2 在同一批曲目上的收益见 [`../v2/report.md`](../v2/report.md)。

### 被评测的 7 个模型

| 来源 | 模型 | 类别数 | 特征 | 分类头 | 训练集内指标（acc / macro-F1） |
|---|---|---:|---|---|---|
| GTZAN | `embed_mert95_gtzan_logreg` | 10 | MERT 末层 768 | LogReg | 0.9099 / 0.9095（5 折均值） |
| GTZAN | `handcrafted_gtzan_svm` | 10 | 手工 204 | SVC-rbf | 0.8228 / 0.8213 |
| GTZAN | `handcrafted_gtzan_hgb` | 10 | 手工 204 | HistGBDT | 0.8278 / 0.8271 |
| FMA | `embed_mert95_L6-12_fma_logreg` | 16 | MERT L6-12 5376 | LogReg | 0.6633 / 0.4836 |
| FMA | `embed_mert95_fma_logreg` | 16 | MERT 末层 768 | LogReg | 0.6100 / 0.4311 |
| FMA | `handcrafted_fma_svm` | 8 | 手工 204 | SVC-rbf | 0.4669 / 0.4655 |
| FMA | `handcrafted_fma_hgb` | 8 | 手工 204 | HistGBDT | 0.4746 / 0.4734 |

> 说明：GTZAN 的 L6-12 实验结果（0.9099）存在于 `runs/reports/`，但对应模型文件未落盘，因此本次只能评测 GTZAN 末层版本。FMA 手工模型为 8 类（FMA small 标签集），不含 Jazz/Blues/Country 等，这会让它在摇滚测试集上天然少了一些「抢答」类别，解读时需注意。

---

## 3. 总体结果

### 3.1 主表

| 排名 | 模型 | Top-1 Rock | 95% Wilson CI | Top-3 含 Rock | P(Rock) 均值 | Top-1 置信度 | 随机基线 | Lift |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 1 | **FMA · MERT-L12** | **64.0%** | [54.2, 72.7] | **83.0%** | 37.7% | 47.7% | 6.25% | **10.24×** |
| 2 | GTZAN · MERT-L12 | 44.0% | [34.7, 53.8] | 78.0% | 33.4% | 56.7% | 10.00% | 4.40× |
| 3 | FMA · MERT-L6-12 | 34.0% | [25.5, 43.7] | 58.0% | 26.3% | 48.2% | 6.25% | 5.44× |
| 4 | FMA · 手工-SVM | 27.0% | [19.3, 36.4] | 48.0% | 18.6% | 43.3% | 12.50% | 2.16× |
| 5 | FMA · 手工-HGB | 26.0% | [18.4, 35.4] | 43.0% | 18.0% | 41.7% | 12.50% | 2.08× |
| 6 | GTZAN · 手工-SVM | 22.0% | [15.0, 31.1] | 57.0% | 17.9% | 42.2% | 10.00% | 2.20× |
| 7 | GTZAN · 手工-HGB | 12.0% | [7.0, 19.8] | 40.0% | 11.8% | 56.6% | 10.00% | 1.20× |

**一句话结论**：跨曲库泛化最好的是 **FMA + MERT 末层 + LogReg（64%）**，比随机猜测高 10 倍；GTZAN 手工模型（尤其是 HGB）几乎退化为随机。

### 3.2 与训练集内指标的落差

| 模型 | 训练集内 acc | 本测试集 acc | 落差 |
|---|---:|---:|---:|
| FMA · MERT-L12 | 61.0% | **64.0%** | **+3.0 pt** |
| FMA · MERT-L6-12 | 66.3% | 34.0% | −32.3 pt |
| FMA · 手工-SVM | 46.7% | 27.0% | −19.7 pt |
| FMA · 手工-HGB | 47.5% | 26.0% | −21.5 pt |
| GTZAN · MERT-L12 | 91.0% | 44.0% | −47.0 pt |
| GTZAN · 手工-SVM | 82.3% | 22.0% | −60.3 pt |
| GTZAN · 手工-HGB | 82.8% | 12.0% | −70.8 pt |

两点必须强调：

1. **训练集内的高分主要反映「同源数据」**。GTZAN 只有 1000 首、100 首 rock，且 5 折交叉验证没有艺术家划分（同一专辑/艺术家的录音会同时出现在训练与验证），90% 的分数不能外推到真实曲库。
2. **唯一不掉分的是 FMA 末层 MERT**，说明 768 维末层表征的「流派语义」最稳；而 L6-12 的高维拼接特征在 FMA 内部最好（66.3%），跨到商业母带的完整歌曲时反而退化到 34%，属于**对 FMA 音频制作风格过拟合**。

---

## 4. 图表

### 4.1 Top-1 / Top-3 与随机基线

![准确率对比](figures/f01_accuracy.png)

- FMA · MERT-L12（64%）明显领先；Top-3 达 83%，意味着多数歌曲的候选集里仍包含 Rock，可用作「候选重排」的输入。
- 红色短线是**各模型自己的随机基线**（10 类 10%、16 类 6.25%、8 类 12.5%）。GTZAN 手工-HGB 的 12% 与 10% 只差 2 个点，不具备实用价值。

### 4.2 Top-1 预测类别分布

![预测分布](figures/f02_pred_distribution.png)

- FMA 系模型的误判几乎全部滑向 **Folk（民谣）**：26 首（L6-12）/ 17 首（L12）。原因是测试集里有大量**钢琴或木吉他开场的摇滚抒情曲**，前 30 秒的音色与配器与民谣高度重合。
- GTZAN 系模型则滑向 **Country**（20 首）与 **Metal**（11 首）——它的 rock 决策边界主要靠电吉他失真与鼓组密度，柔和的摇滚被判成乡村，激烈的被判成金属。
- 这一差异本身说明：**类别体系（taxonomy）比模型容量更影响「错到哪里去」**。

### 4.3 P(Rock) 分布

![P(Rock) 分布](figures/f03_p_rock_box.png)

- FMA · MERT-L12 的中位数最高（35.1%），且上四分位能到 60% 以上，说明它对真实摇滚给出的概率整体更靠前。
- GTZAN 手工-HGB 的中位数仅 3.3%，绝大多数歌曲把 Rock 概率压到接近 0——这与它 12% 的准确率一致，属于**系统性偏移**而非随机噪声。

### 4.4 逐曲命中矩阵

![逐曲命中](figures/f04_hit_heatmap.png)

- 按「被判对次数」排序后可见明显分层：左侧约 1/4 的曲目没有任何模型判对，右侧极少数曲目 7 个模型全对。
- 说明错误不是分散的随机错误，而是**集中在特定子类**（见第 5 节）。

### 4.5 置信度 vs 准确率

![置信度](figures/f05_conf_vs_acc.png)

- FMA 系模型落在对角线下方较近的位置（自信度≈准确率附近），校准尚可。
- **GTZAN 手工-HGB 是典型的「自信但错」**：平均置信度 56.6%，但准确率只有 12%；它的错判样本平均置信度（58.3%）甚至高于判对样本（44.4%）。这类模型不能直接用于线上阈值决策。

### 4.6 跨模型一致性

![跨模型一致性](figures/f06_model_agreement.png)

- 25 首歌被 7 个模型**全部判错**，另 15 首只被 1 个模型判对；而全对的只有 1 首、6 个模型判对的只有 3 首。
- 分布呈「两端重、中间轻」的 U 形尾巴，说明分歧是**系统性的、由音频本身特征驱动**，而不是个别模型的偶然失误。
- 两强模型对照：都对 35 首、只有 FMA 对 29 首、只有 GTZAN 对 9 首、都错 27 首。FMA 的净胜为 +20 首。

### 4.7 推理耗时

![耗时](figures/f07_timing.png)

计时口径：`total_sec` 只覆盖 **100 首的推理循环**；MERT 权重加载与 `librosa` 首次导入（约 29.6 秒）在循环前一次性完成，不计入单首耗时，否则会把 27 秒的权重加载摊到第一首上。

| 指标 | 数值 |
|---|---:|
| 全量总耗时（100 首 × 7 模型 × 3 种特征） | **53.7 s** |
| 单首平均 / 中位数 | 0.535 s / 0.530 s |
| 单首 P90 / 最大 | 0.566 s / 0.611 s |
| 单首特征提取合计（3 种） | 0.444 s |
| ├ MERT 末层嵌入（10 片） | 0.135 s |
| ├ MERT L6-12 嵌入（10 片） | 0.135 s |
| └ 手工特征（10 片） | 0.174 s |
| 单首 7 个模型打分合计 | ≈ 0.09 s |

- **特征是成本主体（83%）**，其中 MERT 两次前向共 0.27 s；分类头本身只在毫秒级（LogReg ≈ 0.2–0.9 ms，SVC/HGB ≈ 5–40 ms）。
- 单首 0.535 s 对应「一首歌一次性跑完全部 7 个模型」的批量场景；线上只跑一个 MERT 模型时约 **0.14 s/首**、只跑一个手工模型时约 **0.18–0.21 s/首**（详见 [v2 报告](../v2/report.md) 的计时层对比）。
- 耗时分布极窄（P90/均值 = 1.06），说明成本主要由「固定 30 秒 × 固定 10 片」决定，与歌曲本身长度无关 —— 这正是 v1 协议在延迟上的优势，也是它在准确率上吃亏的原因（只听到前 30 秒）。

---

## 5. 误差分析

### 5.1 最好模型（FMA · MERT-L12）的 36 个误判去向

| 误判目标 | 数量 | 典型案例 |
|---|---:|---|
| Folk | 17 | Stairway to Heaven、Dust In The Wind、Tears、Hotel California、Wonderwall |
| Experimental | 6 | Baba O'Riley、Time、Sympathy for the Devil、Wish You Were Here |
| Instrumental | 4 | November Rain、Roundabout、Oh My Love、Smells Like Teen Spirit（Patti Smith 翻唱） |
| International | 3 | Bohemian Rhapsody、Peg、That'll Be The Day |
| Electronic | 2 | Won't Get Fooled Again、The Final Countdown |
| Classical | 2 | Let It Be、Imagine |
| Hip-Hop | 2 | Strawberry Fields Forever、We Will Rock You |

**规律非常清晰**：误判集中在

1. **前 30 秒是钢琴/木吉他分解和弦的摇滚抒情曲**（Stairway、Imagine、Let It Be、November Rain、Dust in the Wind、Tears、Alone、Mother、No Surprises、Hotel California）——被判成 Folk/Classical/Instrumental；
2. **前奏是合成器或氛围段落**（Baba O'Riley 的合成器前奏、Won't Get Fooled Again、21st Century Schizoid Man）——被判成 Experimental/Electronic。

也就是说：**模型没听懂「这是摇滚」，而是听懂了「前 30 秒像什么」**。

### 5.2 25 首 7 模型全错的曲目

Boston《More Than a Feeling》、Deep Purple《Soldier Of Fortune》、Eagles《Hotel California》、Europe《The Final Countdown》、Guns N' Roses《November Rain》、Heart《Alone》、John Lennon《A Day in the Life》《Imagine》《Oh My Love》、Kansas《Dust In The Wind》、King Crimson《21st Century Schizoid Man》、Led Zeppelin《Stairway to Heaven》、Patti Smith《Smells Like Teen Spirit》、Pink Floyd《Mother》《Wish You Were Here》、Queen《Don't Stop Me Now》《We Will Rock You》、Rush《Tears》、Steely Dan《Peg》、The Beatles《Let It Be》《Strawberry Fields Forever》、The Who《Baba O'Riley》《Won't Get Fooled Again》、Tom Petty《Free Fallin'》、Yes《Roundabout》。

这批曲目有两个共性：**（a）前奏长、编制稀疏、以原声乐器为主**；**（b）编曲/制作带有实验或古典元素**。它们在「整首歌」尺度上是典型的摇滚，但在「前 30 秒」尺度上确实更像民谣或古典。

### 5.3 置信度校准

| 模型 | 判对时的平均置信度 | 判错时的平均置信度 | 差 |
|---|---:|---:|---:|
| FMA · MERT-L6-12 | 58.1% | 43.1% | +15.0 |
| FMA · MERT-L12 | 51.5% | 40.8% | +10.7 |
| FMA · 手工-HGB | 46.3% | 40.1% | +6.2 |
| FMA · 手工-SVM | 44.9% | 42.7% | +2.2 |
| GTZAN · MERT-L12 | 57.7% | 56.0% | +1.7 |
| GTZAN · 手工-SVM | 39.7% | 42.9% | **−3.2** |
| GTZAN · 手工-HGB | 44.4% | 58.3% | **−13.9** |

只有 FMA 的 MERT 路线具备可用的「置信度＝可靠性」信号；GTZAN 的两个手工模型在校准上是反的，**不能**用置信度阈值过滤低质量结果。

---

## 6. 讨论

**为什么 FMA + MERT 末层最好？**
FMA medium 有 2.5 万首、16 个流派、覆盖独立与商业发行，MERT 末层 768 维已经过大规模自监督学习，对母带风格、混音差异更鲁棒。它的训练集指标不是最高的（61% < L6-12 的 66%），但**跨域迁移最好**，这再次印证「验证集分数高 ≠ 泛化好」。

**为什么 FMA L6-12 反而掉到 34%？**
L6-12 把 6 个中间层拼成 5376 维，在 FMA 内部能捕捉更细的流派线索（+5.3 pt），但这些中间层同时编码了大量**录音/制作风格**信息。测试集是不同年代、不同母带的商业录音，高维特征放大了域偏移，于是「在域内更准」变成了「跨域更脆」。

**为什么 GTZAN 手工模型崩得最厉害？**
GTZAN 的 rock 只有 100 首、来自 2000 年前后的单一来源；手工特征（MFCC/谱对比度/色度等）本质是「音色 + 频谱形状」，没有节奏与结构信息。模型学到的是「GTZAN 那 100 首摇滚的录音指纹」，而不是摇滚的音乐语法。HGB 的 12% 准确率、3.3% 的 P(Rock) 中位数，是**数据集偏差被放大**的极端体现。

**真正的瓶颈是「前 30 秒」而不是模型。**
25 首全错曲目中，绝大多数在整曲尺度上毫无争议地属于摇滚。若把采样窗口扩展到全曲（尤其是副歌/高能量段），这些曲目至少应进入候选集。这与 `toBRecog/v1_vs_v2` 中「Fake Plastic Trees 前奏被判 Folk、全曲判 Rock」的发现一致；在该 13 首小样本实验里，v2 把 MERT 路线的 Top-1 从 5/12 提升到 7/12。本次 100 首结果给出了更大样本的间接证据：**错误的分布形态是「前奏偏差」，而不是「类别边界模糊」**。

---

## 7. 结论

1. 若要在真实曲库上做摇滚识别，当前仓库中应选择 **FMA 训练的 MERT 末层 + LogReg**：Top-1 64%、Top-3 83%、相对随机基线 10.2 倍。
2. **GTZAN 训练的模型不具备跨曲库可用性**（44% / 22% / 12%），其高分仅存在于同源 5 折交叉验证，不应作为线上模型。
3. **模型选型不能只看训练集指标**：L6-12 在 FMA 内最高（66.3%）却在本测试集只有 34%，末层（61.0%）反而拿到 64%。
4. 错误高度结构化：集中在**钢琴/原声开场的摇滚抒情曲**（→Folk/Classical/Instrumental）和**合成器/实验性前奏**（→Experimental/Electronic）。这不是随机误差，而是「前 30 秒」协议的直接后果。
5. 置信度只有 FMA MERT 路线可用于阈值筛选；GTZAN 手工模型存在严重的过度自信（错判置信度 > 判对置信度）。
6. 下一步优先级：**(a)** 用全曲结构采样（`predict-v2`）替换固定前 30 秒 —— 已在 [`../v2/report.md`](../v2/report.md) 完成验证；**(b)** 若要继续用 GTZAN 数据，应做艺术家/专辑级划分并只把 GTZAN 当作小样本微调集；**(c)** 摇滚细分（经典摇滚 / 硬摇滚 / 抒情摇滚 / 前卫摇滚）比 10 类粗粒度更贴近真实业务需求。

---

## 8. 局限

- 测试集**只有 Rock 一类**，无法评估其他流派的误报率，也无法给出 macro-F1；表中「准确率」实为单类召回率。
- 100 首样本下 95% 置信区间宽度约 ±9–10 个百分点，两个模型差距小于 10 pt 时不宜下强结论（例如 27% vs 26% 不可区分）。
- 曲目选择偏向「经典/知名摇滚」，与随机抽样分布不同，可能高估或低估真实场景表现。
- GTZAN 的 L6-12 模型未落盘，未能纳入对照；FMA 手工模型只有 8 类标签，类别空间与其他 5 个模型不一致。
- 本报告只量化「训练来源差异」；采样策略（v1 vs v2）的差异见 [`../v2/report.md`](../v2/report.md) —— v2 在同一批 100 首上把最强模型从 64% 提到 91%。

---

## 9. 产物与复现

```
selfmade_testset_eval/rock_testset_eval/
├── v1/                        # 本目录：v1 口径（前 30 秒 / 等权平均）
│   ├── report.md              # 本报告
│   ├── run_eval.py            # v1 评测脚本（--limit N 调试 / --figures-only 只重画图）
│   ├── run_log.txt            # v1 完整运行日志
│   ├── summary.json           # 总体指标、分子集、计时、环境
│   ├── predictions_long.csv   # 100 首 × 7 模型的长表（Top-1/Top-3/P(Rock)/命中/耗时）
│   ├── per_song.csv           # 逐曲宽表（各模型 Top-1 + 是否命中）
│   ├── figures/               # f01–f07 七张图（含 f07 计时）
│   └── raw/<歌名>.json        # 每首歌 7 个模型的完整概率分布与切片数
└── v2/                        # 结构加权 v2 的评测 + 与 v1 的对比（目录结构同 v1）
```

复现：

```powershell
& '.venv\Scripts\python.exe' selfmade_testset_eval\rock_testset_eval\v1\run_eval.py
```

脚本不修改任何训练产物；模型只读加载，特征按歌现算（MERT 走 CUDA）。100 首推理循环约 54 秒，另需约 30 秒一次性预热（加载 MERT 权重）。
