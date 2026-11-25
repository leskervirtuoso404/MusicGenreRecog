# audio_toolkit 测试报告：13 首真实歌曲的过程记录与结果分析

测试对象：[`normalize_audio.py`](../normalize_audio.py)、[`detect_tempo_key.py`](../detect_tempo_key.py)、[`segment_structure.py`](../segment_structure.py)
素材：`toBRecog/music/`（12 个 FLAC + 1 个 WAV，均为完整歌曲）

---

## 1. 测试环境与素材

| 项目 | 取值 |
|---|---|
| 系统 / 算力 | Windows 11，CPU（未使用 GPU） |
| Python 环境 | 项目自带 `.venv` |
| 关键库 | librosa 1.0.0 / numpy 2.5.3 / soundfile 0.14.0（libsndfile 1.2.2）/ scikit-learn 1.9.1 |
| 素材数量 | 13 首，总时长 3135.5 s（约 52.3 分钟） |
| 采样率 | 44.1 kHz ×10，48 kHz ×3 |
| 时长范围 | 141.0 s ~ 296.7 s |

素材覆盖了摇滚、R&B、电子、DnB、华语流行、独立摇滚等类型，包含中外文曲目，适合检验工具在**不同节奏密度、不同和声复杂度、不同编曲层次**下的表现。

---

## 2. 测试过程记录

测试按"归一化 → 识别"的顺序串成一条完整链路：先把 13 个无损文件转换成工具产出的 MP3，再对 **MP3** 做 BPM/调式与结构分析。这样既验证了工具一，也验证了工具二、三能在归一化产物上正常工作。

### 步骤 1：归一化（工具一）

```bash
python audio_toolkit/normalize_audio.py toBRecog/music -o toBRecog/mp3
```

实际输出（节选）：

```text
输入 13 个文件 -> toBRecog\mp3
目标  22050 Hz / 单声道 / MP3 / 峰值 -1.0 dBFS
------------------------------------------------------------------------------
[ OK ] AC_DC - Rock N Roll Train.flac -> AC_DC - Rock N Roll Train.mp3
       44100 Hz -> 22050 Hz | 261.5s -> 261.5s | 1ch | 增益 -2.8 dB | 1524 KB
[ OK ] Logic - man i is.flac -> Logic - man i is.mp3
       48000 Hz -> 22050 Hz | 269.2s -> 269.2s | 1ch | 增益 -1.9 dB | 1885 KB
[ OK ] 王菲 - 季候风.flac -> 王菲 - 季候风.mp3
       48000 Hz -> 22050 Hz | 277.6s -> 277.6s | 1ch | 增益 +0.0 dB | 1686 KB
...
------------------------------------------------------------------------------
完成：成功 13，跳过 0，失败 0
```

结论：**13/13 成功**，无失败、无跳过，时长全部无损保留（`261.5s -> 261.5s`）。

### 步骤 2 & 3：批量识别

批量脚本 `toBRecog/_batch_test.py` 对每个 MP3 依次调用 `detect_tempo_key.analyze()` 与 `segment_structure.analyze()`（与 CLI 完全相同的代码路径，默认参数：22050 Hz / hop 512 / agg 8 / min-segment 8 / clusters 6 / kernel 64），并记录单曲耗时。

```bash
python toBRecog/_batch_test.py     # 生成 toBRecog/result/summary.json 与每首歌的子文件夹
python toBRecog/_stats.py          # 汇总统计
```

CLI 等价写法（单曲）：

```bash
python audio_toolkit/detect_tempo_key.py "toBRecog/mp3/Michael Jackson - Beat It.mp3"
python audio_toolkit/segment_structure.py "toBRecog/mp3/Michael Jackson - Beat It.mp3" --plot out.png
```

---

## 3. 结果统计

### 3.1 工具一：归一化结果

| 曲目 | 原始采样率 | 时长 | 增益 | 输出体积 | 等效码率 |
|---|---|---|---|---|---|
| AC_DC – Rock N Roll Train | 44100 | 261.5 s | −2.8 dB | 1524 KB | 46.6 kbps |
| Keeno – Communications | 44100 | 248.2 s | −2.9 dB | 1689 KB | 54.4 kbps |
| Logic – man i is | 48000 | 269.2 s | −1.9 dB | 1885 KB | 56.0 kbps |
| Lunak – Cherry Candy | 44100 | 141.0 s | −3.0 dB | 900 KB | 51.1 kbps |
| Michael Jackson – Beat It | 44100 | 258.4 s | −2.0 dB | 1599 KB | 49.5 kbps |
| Michael Jackson – Whatever Happens | 44100 | 296.7 s | −3.8 dB | 1929 KB | 52.0 kbps |
| Radiohead – Fake Plastic Trees | 44100 | 290.7 s | −0.5 dB | 1824 KB | 50.2 kbps |
| Tobu & Michael Shynes – Return To The Wild | 44100 | 198.2 s | −1.8 dB | 1210 KB | 48.8 kbps |
| 周杰伦 – 青花瓷 | 44100 | 239.4 s | −1.8 dB | 1520 KB | 50.8 kbps |
| 方大同 – 1234567 | 44100 | 226.2 s | −0.9 dB | 1466 KB | 51.9 kbps |
| 方大同 – 每天每天 | 44100 | 250.7 s | −1.3 dB | 1635 KB | 52.2 kbps |
| 王菲 – 季候风 | 48000 | 277.6 s | +0.0 dB | 1686 KB | 48.6 kbps |
| 草东没有派对 – 空 | 48000 | 177.7 s | −1.4 dB | 1071 KB | 48.2 kbps |

- 13 个文件全部为 22050 Hz / 单声道 / MP3，时长与源文件**完全一致**。
- 等效码率集中在 46.6–56.0 kbps（均值 ≈ 50.8 kbps），属于 libsndfile 内置 MP3 编码器的常见区间。
- 增益为**负值**占 12/13，说明绝大多数商业母带的峰值已经接近 0 dBFS，归一化实际是在**衰减**；只有 1 首（季候风）需要 +0.0 dB（四舍五入后无变化）。这符合预期：峰值归一化不会把音乐"变响"，只是统一上限。

### 3.2 工具二：BPM 与调式结果

| 曲目 | BPM | 稳定性 | 拍间隔 CV | 调式 | margin | 置信度 |
|---|---|---|---|---|---|---|
| AC_DC – Rock N Roll Train | 117.5 | 78.3% | 0.0256 | A major | 0.060 | 中 |
| Keeno – Communications | 86.1 | 67.4% | 0.0184 | E minor | 0.045 | 低 |
| Logic – man i is | 152.0 | 76.9% | 0.0322 | F minor | 0.202 | 高 |
| Lunak – Cherry Candy | 117.5 | 93.9% | 0.0309 | F minor | 0.212 | 高 |
| Michael Jackson – Beat It | 136.0 | 97.1% | 0.0288 | D# minor | 0.227 | 高 |
| Michael Jackson – Whatever Happens | 95.7 | 76.3% | 0.0242 | D# minor | 0.085 | 中 |
| Radiohead – Fake Plastic Trees | 143.6 | 53.9% | 0.0364 | A major | 0.156 | 高 |
| Tobu & Michael Shynes – Return To The Wild | 123.0 | 72.3% | 0.0410 | F# major | 0.100 | 中 |
| 周杰伦 – 青花瓷 | 107.7 | 92.4% | 0.0284 | A major | 0.025 | 低 |
| 方大同 – 1234567 | 107.7 | 65.7% | 0.0313 | A major | 0.323 | 高 |
| 方大同 – 每天每天 | 172.3 | 88.9% | 0.0296 | C major | 0.096 | 中 |
| 王菲 – 季候风 | 136.0 | 70.3% | 0.0333 | D major | 0.220 | 高 |
| 草东没有派对 – 空 | 92.3 | 42.5% | 0.0410 | A minor | 0.128 | 中 |

### 3.3 工具三：结构识别结果

| 曲目 | 段落数 | 平均段长 | 最长段 | 类别序列 | 类别数 |
|---|---|---|---|---|---|
| AC_DC – Rock N Roll Train | 15 | 17.4 s | 28.1 s（前奏） | `A B B C C B B C C D B E C D F` | 6 |
| Keeno – Communications | 17 | 14.6 s | 22.1 s（副歌） | `A A A A B C D D D D D B A D E D F` | 6 |
| Logic – man i is | 17 | 15.8 s | 27.7 s（间奏候选） | `A B C D D D B E D D D D E E B F F` | 6 |
| Lunak – Cherry Candy | 10 | 14.1 s | 19.1 s（副歌） | `A B B C B D E B C F` | 6 |
| Michael Jackson – Beat It | 14 | 18.5 s | 67.8 s（主歌） | `A B C C D E E E F F D D D B` | 6 |
| Michael Jackson – Whatever Happens | 19 | 15.6 s | 22.9 s（副歌） | `A B B C B D C C C C B E D C C F F A A` | 6 |
| Radiohead – Fake Plastic Trees | 20 | 14.5 s | 27.3 s（主歌） | `A A B B C D E E E C F E E E E C C A E C` | 6 |
| Tobu & Michael Shynes – Return To The Wild | 13 | 15.2 s | 25.8 s（副歌） | `A A B C D E F B B C D E E` | 6 |
| 周杰伦 – 青花瓷 | 14 | 17.1 s | 34.9 s（主歌） | `A B C D B B D B D E E E F F` | 6 |
| 方大同 – 1234567 | 18 | 12.6 s | 22.9 s（主歌） | `A A B B C C A A A B B C C D E C E F` | 6 |
| 方大同 – 每天每天 | 16 | 15.7 s | 35.1 s（副歌） | `A A A A B B C D E C B F F F F F` | 6 |
| 王菲 – 季候风 | 18 | 15.4 s | 22.3 s（重复段落） | `A A B B A C C D B E D D D D D F F F` | 6 |
| 草东没有派对 – 空 | 8 | 22.2 s | 55.9 s（间奏候选） | `A B C C D C E F` | 6 |

两个典型结构图（`--plot` 产物）：

- Beat It（14 段，前奏/主歌/副歌清晰）：![Beat It 结构](figures/structure_beat_it.png)
- 草东《空》（8 段，明显欠分割）：![草东 空 结构](figures/structure_caodong.png)

---

## 4. 结果分析

### 4.1 BPM：分布合理，但"倍频错误"是主要风险

- 统计：min 86.1 / 中位数 117.5 / max 172.3 / 均值 122.1。
- 分档：(0,90) 1 首、[90,120) 6 首、[120,150) 4 首、[150,+) 2 首。中位数 117.5 BPM 落在流行/摇滚最常见的 100–130 区间，整体分布符合真实曲库。
- **13 首的 `octave_shift` 全部为 0**，即倍频折叠机制一次都没触发——因为 `beat_track` 返回的值本来就落在 [60,180) 内。这说明折叠只能处理"超出区间"的情况，**无法纠正"在区间内但错了 2 倍"**：
  - `Keeno – Communications`（DnB）报 86.1，而 DnB 的常见速度是 174 BPM（≈86×2），且该曲拍间隔 CV 只有 0.0184（极其规整），高度疑似**半速锁定**。
  - `Radiohead – Fake Plastic Trees` 报 143.6，而这首慢板作品通常按 ~72 BPM 感受，属于上报了一倍。
  - `方大同 – 每天每天` 报 172.3，也可能是 86 的两倍（无法仅凭音频判定）。
- 结论：BPM 数值"自洽"，但对**半速/倍速曲风**（DnB、慢摇、trap）需要结合 `bpm/2`、`bpm*2` 两个候选人工确认。建议后续在输出里直接给出倍频候选列表。

### 4.2 速度稳定性：与拍间隔变异系数显著负相关

- 稳定性：min 42.5% / 中位数 76.3% / max 97.1%。
- CV：min 0.0184 / 中位数 0.0309 / max 0.0410。
- 两者相关系数 **r = −0.432**，方向符合物理直觉：拍间隔越不稳定（CV 越大），局部 tempo 落在主 BPM ±3% 内的比例越低。
- 相关系数绝对值不高，说明两个指标**并不冗余**：
  - `Everyday`（每天每天）稳定性 88.9% 但 CV 0.0296，节奏规整；
  - `草东 – 空` 稳定性仅 42.5%，CV 0.0410，是全部素材中最不规整的一首，与"独立摇滚段落间速度/密度变化大"的听感一致。
  - `Radiohead – Fake Plastic Trees` 稳定性 53.9%：该曲大量段落只有人声+木吉他，鼓组稀疏，起音强度包络本身波动大，导致检测到的局部 tempo 摇摆。

### 4.3 调式：大小调接近均衡，A 为主音高度集中

- 大调 7 首 / 小调 6 首，几乎对半，符合混合曲库。
- **主音分布：A 5 首（38%）、D# 2 首、F 2 首，其余各 1 首**。A 主音占比明显偏高，其中有 4 首是 A major。华语与流行/摇滚曲目中吉他常用调（A、E、D、G）本就高频，可以解释一部分，但也不能排除 Krumhansl-Kessler 模板对 A 大调的结构性偏好——这是该方法已知的偏置，需要在更大样本上复核。
- 置信度分布：**高 6 / 中 5 / 低 2**，说明皮尔逊相关 + margin 分级在真实曲库上能拉开差距（早期用裸余弦时 13 首会全部落到"低"）。
- 两个低置信样本的 margin 都很小（Keeno 0.045、青花瓷 0.025），且次选分别是 E minor 与 D major——都是与首选构成五度/关系调关系的调，符合"调性模糊"的典型表现。
- **调音偏移绝对值最大仅 0.17 半音**：13 首全部是标准 A440 调音，`estimate_tuning` 的修正量极小。这反过来说明：如果素材换成现场版、老唱片或非标准调音，该项才会真正起作用。

### 4.4 结构：段落粒度稳定在 15 s 左右

- 段落数：min 8 / 中位数 16 / max 20 / 均值 15.3；平均段长 16.1 s。
- **段落数与歌曲时长相关系数 r = 0.857**，强正相关。这说明工具本质上是按"约 15 秒一个结构单元"在切分，而不是按"每首歌固定几段"——对 2–5 分钟的流行曲是合理先验，但对结构更稀疏的曲风（后摇、古典、氛围）会切得过碎。
- 功能标签在 199 个段落上的分布：

| 标签 | 段数 | 占比 |
|---|---|---|
| 副歌 | 68 | 34.2% |
| 重复段落 | 49 | 24.6% |
| 主歌 | 42 | 21.1% |
| 间奏/桥段（候选） | 18 | 9.0% |
| 前奏 | 10 | 5.0% |
| 尾奏 | 8 | 4.0% |
| 尾奏（候选） | 3 | 1.5% |
| 前奏（候选） | 1 | 0.5% |

- 首/尾段识别：13 首中有 **11 首**判出了明确的"前奏"，尾奏相关标签覆盖 11 首，说明"首段短且能量低"的规则在商业流行素材上命中率较高。
- **"副歌"占比偏高（34.2%，平均每曲 5.2 段）**。副歌在流行曲中通常出现 3–4 次，5.2 段说明聚类时副歌类别"吸收"了部分主歌或重复段落——尤其是主歌与副歌共用和弦进行的作品（青花瓷、1234567 都属于此类）。
- 类别数固定为 6 是 `--clusters` 的**先验设定**，不是算法推断结果，报告中不应把"6 类"当作发现。

### 4.5 耗时

| 指标 | 数值 |
|---|---|
| 单曲（BPM + 调式 + 结构，全长） | 中位数 3.0 s |
| 最快 / 最慢 | 1.6 s / 10.2 s |
| 13 首总耗时 | 43.7 s |
| 排除首曲预热后的均值 | 2.8 s |

首曲 10.2 s 明显偏高，是 librosa/sozr 首次调用的预热（JIT 编译 + 库加载）；稳定后单曲 2–3.5 s，完全可以支撑批量处理（52 分钟素材约 44 秒处理完，实时率约 70×）。

---

## 5. 发现的问题与异常

| # | 现象 | 涉及曲目 | 原因 | 影响 |
|---|---|---|---|---|
| 1 | BPM 上报一倍/一半 | Keeno（86.1 vs ~174）、Fake Plastic Trees（143.6 vs ~72）、每天每天（172.3） | `beat_track` 锁定半速/倍速拍；折叠区间 [60,180) 无法纠正"区间内的错倍频" | 慢速与 DnB 曲风的 BPM 需人工复核 |
| 2 | 前奏被高估 | AC_DC – Rock N Roll Train 首段 28.1 s 判为"前奏" | 首段判定只依据"时长 ≤25% + 能量低于均值 2 dB"，长前奏/弱起主歌会被误判 | 首段功能名不可全信，边界时刻仍可用 |
| 3 | 段落欠分割 | 草东 – 空（8 段 / 最长 55.9 s） | 该曲段落内部动态变化小、和声重复度高，novelty 峰不足 | 结构图会显得"太粗"，需调小 `--min-segment` 或 `--kernel-size` |
| 4 | 相邻同类段被合并成超长段 | Beat It（67.8 s 主歌） | 两个主歌落在同一聚类且相邻，`--merge` 关闭后仍因边界未被检出而连成一段 | 主歌时长被高估 |
| 5 | 副歌类别吸收过多段落 | 全部（34.2% 判为副歌） | "重复次数最多 + 能量最高"规则对和声同构歌曲不敏感 | 功能名只能当作"粗标签" |
| 6 | 同一首歌 FLAC / MP3 结果略有差异 | Beat It：FLAC 15 段 → MP3 14 段；BPM/调式不变 | MP3 有损编码使个别 novelty 峰强度变化，跨过 `peak_pick` 阈值 | 边界对编码差异敏感（±1 段），宏观序列不变 |
| 7 | 聚类数固定 | 全部（13 首均为 6 类） | `--clusters` 默认 6 是用户先验 | 不能据此评价"歌曲有几类段落" |

上述问题都是**方法本身的固有边界**，不是实现 bug：现有实现对每一首都能给出自洽结果，失败点集中在语义推断（BPM 倍频、功能名）而非数值计算。

---

## 6. 结论与改进建议

### 6.1 结论

1. **可用性**：13/13 全部跑通，无崩溃、无解码失败；归一化产物可被项目 `src.common.audio.load()` 直接读取，链路闭合。
2. **BPM/调式**：BPM 分布与稳定性指标自洽（r = −0.43），调式置信度能有效分层（高 6 / 中 5 / 低 2），皮尔逊模板匹配相比最初的余弦方案判别力明显改善。
3. **结构**：能稳定给出 0.1 s 精度的段落边界与重复模式（序列），作为"结构可视化/人工标注辅助"是合格的；功能名属于启发式推断，准确率取决于曲风。
4. **效率**：单曲 3 s 左右，具备批量处理实用价值。

### 6.2 改进建议（按优先级）

1. **BPM 输出倍频候选**：同时给出 `bpm/2`、`bpm`、`bpm*2` 三个候选及其稳定性得分，让用户按曲风选择，而不是只报一个数。
2. **结构聚类数自适应**：用轮廓系数或层次聚类距离的"最大间隙"自动估计 k，替代默认 6，并在输出中标注"自动估计"和"用户指定"两种模式。
3. **副歌判定加约束**：要求副歌类别至少出现 2 次且**首次出现位置不在前 20%**，避免把开场的高能量段落归入副歌。
4. **前奏判定改用和声距离**：比较首段与后续段落的色度距离，只有当首段既短又"和声上独立"时才判为前奏，减少 AC/DC 这类误判。
5. **边界后处理**：对相邻且同类、但中间 novelty 峰明显的段落保留边界（当前 `--merge` 是无条件合并）。
6. **与流派识别的联动**：用结构结果提取"副歌片段"单独做流派推理，比整曲平均更贴合人类听感，也可作为可解释性证据。

---

## 7. 复现方式

```bash
# 1) 归一化
python audio_toolkit/normalize_audio.py toBRecog/music -o toBRecog/mp3

# 2) 批量识别 + 统计（脚本位于测试目录）
python toBRecog/_batch_test.py     # -> toBRecog/result/summary.json + 每首歌的子文件夹
python toBRecog/_stats.py

# 3) 单曲复核（CLI）
python audio_toolkit/detect_tempo_key.py "toBRecog/mp3/Michael Jackson - Beat It.mp3" --json out.json
python audio_toolkit/segment_structure.py "toBRecog/mp3/Michael Jackson - Beat It.mp3" --plot out.png
```

产物位置：归一化结果 `toBRecog/mp3/`、识别结果 `toBRecog/result/`（`summary.json` 为全量汇总，每首歌一个同名子文件夹，内含 `tempo_key.json`、`structure.json`、`structure.png`）、结构图 `audio_toolkit/docs/figures/`。其中 `toBRecog/music/` 原始无损音频体积过大，已由 `.gitignore` 排除，其余测试产物正常入库。
