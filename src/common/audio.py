"""音频读取：统一解码为指定采样率的单声道 float32。

两个数据集的原始规格本就一致（GTZAN wav 22.05kHz 单声道，FMA mp3 44.1kHz 立体声），
这里统一成 22.05kHz 单声道，损坏/无法解析的文件返回 None 由上层跳过。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

TARGET_SR = 22050


def probe(path: str | Path) -> tuple[float, bool]:
    """只读文件头，返回 (时长秒, 是否可解码)。不真正解码，速度很快。"""
    try:
        info = sf.info(str(path))
    except Exception:
        return float("nan"), False
    if info.frames <= 0 or info.samplerate <= 0:
        return float("nan"), False
    return float(info.frames / info.samplerate), True


def _resample(y: np.ndarray, native_sr: int, target_sr: int) -> np.ndarray:
    if native_sr == target_sr:
        return y
    try:
        import soxr

        return soxr.resample(y, native_sr, target_sr, quality="HQ")
    except ImportError:
        import librosa

        return librosa.resample(y, orig_sr=native_sr, target_sr=target_sr)


def load(
    path: str | Path,
    sr: int = TARGET_SR,
    max_seconds: float | None = None,
) -> np.ndarray | None:
    """解码为单声道 float32。失败（文件损坏等）返回 None。

    max_seconds 用于只读取单曲前若干秒（默认全部读取）。
    """
    try:
        with sf.SoundFile(str(path)) as f:
            native_sr = f.samplerate
            frames = int(max_seconds * native_sr) if max_seconds else -1
            data = f.read(frames=frames, dtype="float32", always_2d=True)
    except Exception:
        return None

    if data.size == 0:
        return None

    y = data.mean(axis=1)  # 立体声 -> 单声道
    y = _resample(y, native_sr, sr)
    return np.ascontiguousarray(y, dtype=np.float32)
