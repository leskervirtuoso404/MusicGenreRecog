# 工具一：音频归一化（WAV / FLAC → 项目可用 MP3）

脚本：[`../normalize_audio.py`](../normalize_audio.py)

## 1. 概述

把任意来源的歌曲（WAV / FLAC / AIFF / OGG）统一转换成**本项目可直接读取的 MP3**：

| 目标属性 | 取值 | 与项目的关系 |
|---|---|---|
| 采样率 | 22050 Hz | 与 `configs/default.yaml` 的 `audio.sample_rate` 完全一致 |
| 声道 | 单声道 | 与 `src/common/audio.py` 的 `mono=True` 读取方式一致 |
| 格式 | MP3（MPEG Layer III） | `src.common.audio.load()` 可直接解码 |
| 峰值电平 | −1.0 dBFS（可调） | 统一响度基准，避免削波失真 |

转换后既可以直接喂给 `python -m src.cli predict --audio xxx.mp3`，也可以作为数据集补充样本。

## 2. 依赖

```text
soundfile >= 0.13（底层 libsndfile >= 1.1，原生支持写 MP3）
librosa    >= 0.10（重采样 soxr_hq）
numpy
```

> 关键点：**不需要 ffmpeg**。libsndfile 1.1 起自带 MP3 编码器，本机实测 `libsndfile 1.2.2` 可直接 `sf.write(..., format="MP3")`。

## 3. 用法

```bash
# 单文件：输出到同目录，得到 song.mp3
python audio_toolkit/normalize_audio.py "toBRecog/music/王菲 - 季候风.flac"

# 整目录批量：输出到指定目录，保留子目录结构
python audio_toolkit/normalize_audio.py toBRecog/music -o data/mp3

# 只要前 30 秒（与项目 clip_seconds 对齐）、峰值压到 -3 dBFS
python audio_toolkit/normalize_audio.py song.wav --max-seconds 30 --peak-db -3

# 递归子目录 + 覆盖已有输出
python audio_toolkit/normalize_audio.py dataset/raw -o dataset/mp3 --recursive --overwrite
```

### 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `input` | 必填 | 输入音频文件或目录 |
| `-o, --out` | 与输入同目录 | 输出目录；目录输入时按相对路径重建结构 |
| `--target-sr` | `22050` | 目标采样率，改动前请同步修改项目配置 |
| `--peak-db` | `-1.0` | 峰值归一化目标（dBFS），`0` 表示不改动电平 |
| `--no-normalize` | 关 | 完全关闭峰值归一化 |
| `--max-seconds` | `0` | 只保留前 N 秒，`0` 为全长 |
| `--recursive` | 关 | 目录输入时递归子目录 |
| `--overwrite` | 关 | 覆盖已存在的输出文件 |

### 输出示例

```text
输入 13 个文件 -> audio_toolkit/_out
目标  22050 Hz / 单声道 / MP3 / 峰值 -1.0 dBFS
------------------------------------------------------------------------------
[ OK ] Michael Jackson - Beat It.flac -> Michael Jackson - Beat It.mp3
       44100 Hz -> 22050 Hz | 258.4s -> 60.0s | 1ch | 增益 -1.5 dB | 378 KB
[ OK ] 王菲 - 季候风.flac -> 王菲 - 季候风.mp3
       48000 Hz -> 22050 Hz | 277.6s -> 60.0s | 1ch | 增益 +1.0 dB | 378 KB
------------------------------------------------------------------------------
完成：成功 13，跳过 0，失败 0
```

状态行含义：`[ OK ]` 成功、`[SKIP]` 输出已存在（未加 `--overwrite`）、`[FAIL]` 该文件失败（不影响其余文件），退出码 `0` 表示全部成功。

## 4. 技术路线

### 4.1 解码：soundfile 而非 librosa.load

```python
data, sr = sf.read(str(path), dtype="float32", always_2d=True)  # (n_samples, n_channels)
y = data.mean(axis=1)                                            # 混单声道
```

- `soundfile` 直接绑定 libsndfile，FLAC/WAV 解码**不经过中间格式**，也便于拿到原始采样率与声道数。
- `always_2d=True` 把单声道文件也变成二维，避免 `.mean(axis=1)` 在单声道时退化成标量。
- 用**均值**混单而不是只取左声道：保留声像两侧的能量，避免相位抵消（相比直接相加再除 2，均值等价且不会溢出）。

### 4.2 重采样：soxr_hq

```python
librosa.resample(y, orig_sr=sr, target_sr=22050, res_type="soxr_hq")
```

- 采样率不一致时用 SoXR 高质量重采样器，抗混叠滤波优于 `res_type="kaiser_best"` 的速度、优于默认 `"soxr_hq"` 之下的低质量档。
- 已经等于 22050 Hz 时直接跳过，避免无谓的二次插值。

### 4.3 峰值归一化

```python
peak = float(np.max(np.abs(y)))
gain = 10 ** (target_db / 20) / peak
y *= gain
```

- 取全曲**绝对峰值**（而不是 RMS）归一到 −1 dBFS：MP3 编码会引入过冲，留 1 dB 余量可避免解码后削波。
- 用单一增益（线性缩放）而非逐段压缩，**不改变动态范围**，对后续特征提取（MFCC/RMS）不引入额外失真。
- 峰值接近 0（静音文件）时跳过，防止除零放大噪声。

### 4.4 编码：libsndfile 原生 MP3

```python
sf.write(str(dst), y, 22050, format="MP3")
```

- 免装 ffmpeg，跨平台一致；默认码率对流派识别足够（实验 60 秒约 380 KB，约 50 kbps 等效）。
- 输出后立即用 `sf.info()` 回读，把**实际**采样率、时长、声道数写进日志，而不是回显假设值。

## 5. 处理流程

```text
输入文件
  │
  ├─(1) 判断输出是否已存在 ──是且无 --overwrite──> [SKIP]
  │
  ├─(2) sf.read 解码 float32，记录原始 sr / 声道 / 时长
  │
  ├─(3) 多声道均值 → 单声道
  │
  ├─(4) 采样率 == 22050 ? ──否──> soxr_hq 重采样
  │
  ├─(5) --max-seconds > 0 ? ──是──> 截取前 N 秒
  │
  ├─(6) 峰值归一化到 --peak-db（可关闭），记录增益 dB
  │
  ├─(7) 建输出目录 → sf.write(format="MP3")
  │
  └─(8) sf.info 回读校验 → 打印 [ OK ] 与统计行
```

批量模式下第 (2)–(8) 步对每个文件独立执行，单个文件异常只记 `[FAIL]`，不中断整批。

## 6. 参数调优建议

- **要不要改采样率**：只有当你需要与项目配置保持一致时才用 22050。若后续改用 MERT 路线，Embedder 内部会自行重采样到 24 kHz，这里保持 22050 依然正确，只是多一次重采样。
- **`--peak-db`**：默认 −1 适合做识别。若还要做听觉试听或响度对齐，建议改成 −3 或改用 `--no-normalize` 保留原始电平。
- **`--max-seconds`**：项目的 `clip_seconds` 是 30，做快速验证时可以只转前 30/60 秒，转换和后续分析都更快。
- **`--overwrite`**：批量重跑时务必显式加上，否则默认跳过会让人误以为转换生效。

## 7. 局限性

1. **有损转换**：MP3 会丢弃高频细节，若原始素材本身是 MP3 再转一次属于二次有损（工具允许这样做，但无意义）。
2. **不做响度标准化**：只对齐峰值，不对齐 LUFS。不同母带水平的歌曲 RMS 仍可能相差 6–10 dB，跨曲目比较能量类特征时需注意。
3. **不写标签**：不保留 ID3（曲名/艺术家），文件名即标识。
4. **单进程**：批量以顺序方式处理。上百首以上的规模建议外层用多进程分片调用（参考项目里 MERT 特征提取的并发做法）。
5. **采样率上限**：libsndfile 的 MP3 编码器对极高采样率支持有限，把 `--target-sr` 设到 48000 以上时建议先小批量验证。

## 8. 实测记录

环境：`soundfile 0.14.0` / `libsndfile 1.2.2` / `librosa 1.0.0` / `numpy 2.5.3`。

对 `toBRecog/music` 下 13 个文件（11 个 FLAC + 1 个 WAV，44.1 kHz 或 48 kHz，多为立体声）执行：

```bash
python audio_toolkit/normalize_audio.py toBRecog/music -o audio_toolkit/_out --max-seconds 60
```

结果：**13/13 成功，0 失败**；全部转为 22050 Hz 单声道 MP3，增益区间 −3.0 dB ~ +1.0 dB，60 秒文件体积 352–421 KB；用项目自身的 `src.common.audio.load()` 回读得到 `(1323000,)` 采样点，即 60 s × 22050 Hz，长度完全对齐。
