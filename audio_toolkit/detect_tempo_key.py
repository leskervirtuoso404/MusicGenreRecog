"""BPM 与调式识别工具（纯 librosa，无需额外模型）。

技术路线：
    BPM  : onset 强度包络 -> 全局节拍跟踪 / 局部 tempo 曲线 -> 倍频折叠 -> 稳定性
    调式  : chroma_cqt（带调音估计）-> 12 维音级画像 -> 与 Krumhansl-Kessler
            24 个调性模板做皮尔逊相关 -> Top-k + margin 置信度

用法：
    python audio_toolkit/detect_tempo_key.py song.flac
    python audio_toolkit/detect_tempo_key.py toBRecog/music --json report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np

PITCHES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Kessler 调性感知模板（音级权重）
MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)


def load_audio(path: Path, sr: int, max_seconds: float) -> np.ndarray:
    y, _ = librosa.load(str(path), sr=sr, mono=True, duration=max_seconds or None)
    if y.size == 0:
        raise ValueError("音频为空或无法解码")
    return y


def fold_tempo(bpm: float, low: float = 60.0, high: float = 180.0) -> tuple[float, int]:
    """把 BPM 折叠到 [low, high)；返回 (折叠后 BPM, 折叠次数)，负数表示减半。"""
    shift = 0
    while bpm < low and bpm > 0:
        bpm *= 2.0
        shift += 1
    while bpm >= high and bpm > 0:
        bpm /= 2.0
        shift -= 1
    return bpm, shift


def estimate_bpm(y: np.ndarray, sr: int, hop: int) -> dict:
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo_raw, beats = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sr, hop_length=hop, trim=False
    )
    bpm_raw = float(np.atleast_1d(tempo_raw)[0])
    bpm, shift = fold_tempo(bpm_raw)

    # 逐帧 tempo 曲线：衡量速度稳定性，也用于发现变速段落
    curve = np.atleast_1d(
        librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=hop, aggregate=None)
    )
    curve = curve[np.isfinite(curve)]
    if curve.size:
        tol = 0.03 * bpm
        stability = float(np.mean(np.abs(curve - bpm) <= tol))
        curve_median = float(np.median(curve))
    else:
        stability = 0.0
        curve_median = bpm

    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=hop)
    intervals = np.diff(beat_times)
    beat_cv = float(np.std(intervals) / np.mean(intervals)) if intervals.size else float("nan")

    return {
        "bpm": round(bpm, 1),
        "bpm_raw": round(bpm_raw, 1),
        "octave_shift": shift,
        "stability": round(stability, 3),
        "local_tempo_median": round(curve_median, 1),
        "beats": int(len(beats)),
        "beat_interval_cv": None if not np.isfinite(beat_cv) else round(beat_cv, 4),
    }


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    """皮尔逊相关：比余弦更适合与调性感知模板比较（需中心化）。"""
    a = a - a.mean()
    b = b - b.mean()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def estimate_key(y: np.ndarray, sr: int, hop: int, topk: int = 3) -> dict:
    tuning = float(librosa.estimate_tuning(y=y, sr=sr))
    # chroma_cqt 比 chroma_stft 的音高分辨率更高；tuning 修正整体音高偏移
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop, tuning=tuning)
    profile = chroma.mean(axis=1)

    candidates = []
    for i in range(12):
        for mode, tpl in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            candidates.append({
                "key": f"{PITCHES[i]} {mode}",
                "score": _corr(profile, np.roll(tpl, i)),
            })
    candidates.sort(key=lambda c: c["score"], reverse=True)

    best, second = candidates[0], candidates[1]
    margin = best["score"] - second["score"]
    if margin >= 0.15:
        confidence = "高"
    elif margin >= 0.05:
        confidence = "中"
    else:
        confidence = "低（调性模糊或转调）"

    return {
        "key": best["key"],
        "key_score": round(best["score"], 4),
        "runner_up": second["key"],
        "margin": round(margin, 4),
        "confidence": confidence,
        "tuning_offset": round(tuning, 3),
        "topk": [
            {"key": c["key"], "score": round(c["score"], 4)}
            for c in candidates[: max(1, topk)]
        ],
    }


def analyze(path: Path, sr: int, hop: int, max_seconds: float, topk: int) -> dict:
    y = load_audio(path, sr, max_seconds)
    duration = len(y) / sr
    if duration < 1.0:
        raise ValueError(f"音频过短（{duration:.2f}s），至少需要 1 秒")
    return {
        "file": str(path),
        "duration": round(duration, 2),
        "sample_rate": sr,
        "tempo": estimate_bpm(y, sr, hop),
        "key": estimate_key(y, sr, hop, topk),
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="识别歌曲 BPM 与调式")
    ap.add_argument("audio", help="音频文件路径（wav / flac / mp3 均可）")
    ap.add_argument("--sr", type=int, default=22050, help="分析采样率，默认 22050")
    ap.add_argument("--hop", type=int, default=512, help="帧移，默认 512")
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help="仅分析前 N 秒，0 表示全长（默认）")
    ap.add_argument("--topk", type=int, default=3, help="调式候选数，默认 3")
    ap.add_argument("--json", default=None, help="把结果写入 JSON 文件")
    args = ap.parse_args(argv)

    path = Path(args.audio)
    if not path.exists():
        print(f"错误：找不到文件 {path}", file=sys.stderr)
        return 2

    try:
        result = analyze(path, args.sr, args.hop, args.max_seconds, args.topk)
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    t, k = result["tempo"], result["key"]
    print(f"文件      {result['file']}")
    print(f"时长      {result['duration']:.1f}s @ {result['sample_rate']} Hz")
    print("-" * 62)
    print(f"BPM       {t['bpm']:.1f}   （原始检测 {t['bpm_raw']:.1f}，"
          f"倍频调整 {t['octave_shift']:+d}）")
    print(f"速度稳定性 {t['stability'] * 100:.0f}%   "
          f"拍点数 {t['beats']}   "
          f"拍间隔变异系数 {t['beat_interval_cv']}")
    print(f"调式      {k['key']}   （置信度：{k['confidence']}，"
          f"与次选 {k['runner_up']} 相差 {k['margin']:.3f}）")
    print(f"调音偏移  {k['tuning_offset']:+.2f} 半音")
    print("调式候选：")
    for rank, c in enumerate(k["topk"], 1):
        print(f"  {rank}. {c['key']:<10s} {c['score']:.4f}")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已写入 {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
