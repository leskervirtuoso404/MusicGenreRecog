"""特征提取。

两条路线各取所需：
  路线 A（传统基线）：`segment_features` —— 帧级手工特征在 3 秒切片内做 mean/std，
                     得到固定长度向量喂给 SVM / GBDT。
  路线 C（预训练）：直接用波形喂预训练 backbone，只需 `load()`；`logmel` 备用。

设计要点：帧级特征先在整首歌上算一遍，再按切片聚合。
这样每首歌只需一次 STFT，比"先切音频再逐片提特征"快数倍，且结果等价（均值可交换）。
缓存体积：每首 (10 切片, 102 维) float32 ≈ 4 KB。
"""

from __future__ import annotations

import numpy as np

# 帧级特征维度构成：mfcc 20 + 质心/带宽/滚降/平坦度 4 + 对比度 7 + zcr 1 + rms 1 + chroma 12 + tonnetz 6
N_MFCC = 20


def _stft(y: np.ndarray, sr: int, cfg) -> np.ndarray:
    import librosa

    return np.abs(
        librosa.stft(
            y,
            n_fft=cfg["features.n_fft"],
            hop_length=cfg["features.hop_length"],
        )
    )


def frame_features(y: np.ndarray, sr: int, cfg) -> np.ndarray:
    """逐帧手工特征，形状 (n_frames, D)。"""
    import librosa

    n_fft = cfg["features.n_fft"]
    hop = cfg["features.hop_length"]
    fmin = cfg["features.fmin"]
    fmax = cfg["features.fmax"]

    S = _stft(y, sr, cfg)
    mel = librosa.feature.melspectrogram(
        S=S**2, sr=sr, n_mels=cfg["features.n_mels"], fmin=fmin, fmax=fmax
    )
    logmel_db = librosa.power_to_db(mel, ref=np.max, top_db=cfg["features.top_db"])
    chroma = librosa.feature.chroma_stft(S=S, sr=sr)

    blocks = [
        librosa.feature.mfcc(S=logmel_db, n_mfcc=N_MFCC),
        librosa.feature.spectral_centroid(S=S, sr=sr),
        librosa.feature.spectral_bandwidth(S=S, sr=sr),
        librosa.feature.spectral_rolloff(S=S, sr=sr),
        librosa.feature.spectral_flatness(S=S),
        librosa.feature.spectral_contrast(S=S, sr=sr),
        librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop),
        librosa.feature.rms(S=S),
        chroma,
        librosa.feature.tonnetz(chroma=chroma, sr=sr),
    ]

    # 不同 librosa 版本对边界的处理可能让帧数差 1，统一截断到最短
    n_frames = min(b.shape[1] for b in blocks)
    return np.concatenate([b[:, :n_frames] for b in blocks], axis=0).T.astype(np.float32)


def segment_features(y: np.ndarray, sr: int, cfg) -> np.ndarray:
    """把帧级特征按 3 秒切片聚合成 (n_segments, 2D)。"""
    feats = frame_features(y, sr, cfg)
    hop = cfg["features.hop_length"]
    per_seg = int(round(cfg["audio.segment_seconds"] * sr / hop))
    n_seg = feats.shape[0] // per_seg
    if n_seg == 0:
        return np.empty((0, feats.shape[1] * 2), dtype=np.float32)

    trimmed = feats[: n_seg * per_seg].reshape(n_seg, per_seg, -1)
    out = np.concatenate([trimmed.mean(axis=1), trimmed.std(axis=1)], axis=1)
    return out.astype(np.float32)


def logmel(y: np.ndarray, sr: int, cfg) -> np.ndarray:
    """log-mel 频谱（dB），形状 (n_mels, n_frames)。路线 B / 可视化备用。"""
    import librosa

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=cfg["features.n_fft"],
        hop_length=cfg["features.hop_length"],
        n_mels=cfg["features.n_mels"],
        fmin=cfg["features.fmin"],
        fmax=cfg["features.fmax"],
        power=2.0,
    )
    return librosa.power_to_db(
        mel, ref=np.max, top_db=cfg["features.top_db"]
    ).astype(np.float32)
