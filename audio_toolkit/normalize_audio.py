"""音频归一化工具：WAV / FLAC 等无损音频 -> 本项目可用的 MP3。

处理链：
    解码 -> 混为单声道 -> 重采样 22050 Hz -> 峰值归一化 -> 可选截断 -> MP3 编码

用法：
    python audio_toolkit/normalize_audio.py song.flac
    python audio_toolkit/normalize_audio.py toBRecog/music -o audio_toolkit/out
    python audio_toolkit/normalize_audio.py song.wav --max-seconds 30 --peak-db -3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

INPUT_EXTS = {".wav", ".flac", ".aiff", ".aif", ".ogg"}
TARGET_SR = 22050  # 与本项目 configs/default.yaml 的 audio.sample_rate 一致


def read_mono(path: Path) -> tuple[np.ndarray, int]:
    """读取任意声道数的音频并混为单声道 float32。"""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.size == 0:
        raise ValueError("文件为空")
    return data.mean(axis=1), int(sr)


def resample(y: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if sr == target_sr:
        return y
    return librosa.resample(y, orig_sr=sr, target_sr=target_sr, res_type="soxr_hq")


def peak_normalize(y: np.ndarray, target_db: float) -> tuple[np.ndarray, float, float]:
    """把峰值归一到 target_db（dBFS），返回 (处理后音频, 原峰值, 增益倍数)。"""
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak <= 1e-9:
        return y, peak, 1.0
    target = 10.0 ** (target_db / 20.0)
    gain = target / peak
    return y * gain, peak, gain


def convert_one(
    src: Path,
    dst: Path,
    target_sr: int,
    target_db: float,
    do_normalize: bool,
    max_seconds: float,
    overwrite: bool,
) -> dict:
    if dst.exists() and not overwrite:
        return {"src": src, "dst": dst, "status": "skip", "note": "输出已存在"}

    y, sr = read_mono(src)
    orig_duration = len(y) / sr

    y = resample(y, sr, target_sr)
    if max_seconds > 0:
        y = y[: int(round(max_seconds * target_sr))]

    peak_before, gain = 0.0, 1.0
    if do_normalize:
        y, peak_before, gain = peak_normalize(y, target_db)

    dst.parent.mkdir(parents=True, exist_ok=True)
    # libsndfile >= 1.1 支持直接写 MP3（MPEG Layer III），无需 ffmpeg
    sf.write(str(dst), y, target_sr, format="MP3")

    info = sf.info(str(dst))
    return {
        "src": src,
        "dst": dst,
        "status": "ok",
        "orig_sr": sr,
        "orig_duration": orig_duration,
        "duration": info.duration,
        "channels": info.channels,
        "sr": info.samplerate,
        "peak_before": peak_before,
        "gain_db": 20.0 * np.log10(gain) if gain > 0 else 0.0,
        "size_kb": dst.stat().st_size / 1024,
    }


def collect_inputs(target: Path, recursive: bool) -> list[Path]:
    if target.is_file():
        return [target]
    pattern = "**/*" if recursive else "*"
    return sorted(
        p for p in target.glob(pattern)
        if p.is_file() and p.suffix.lower() in INPUT_EXTS
    )


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(
        description="把 WAV / FLAC 归一化为 22050 Hz 单声道 MP3（本项目可直接读取）"
    )
    ap.add_argument("input", help="输入音频文件或目录")
    ap.add_argument("-o", "--out", default=None,
                    help="输出目录；单文件时可省略，默认与输入同目录")
    ap.add_argument("--target-sr", type=int, default=TARGET_SR, help="目标采样率，默认 22050")
    ap.add_argument("--peak-db", type=float, default=-1.0,
                    help="峰值归一化目标（dBFS），默认 -1.0；取 0 表示不调整")
    ap.add_argument("--no-normalize", action="store_true", help="关闭峰值归一化")
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help="截取前 N 秒，0 表示保留全长（默认）")
    ap.add_argument("--recursive", action="store_true", help="目录输入时递归子目录")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已存在的输出")
    args = ap.parse_args(argv)

    src_path = Path(args.input)
    if not src_path.exists():
        print(f"错误：输入不存在 {src_path}", file=sys.stderr)
        return 2

    files = collect_inputs(src_path, args.recursive)
    if not files:
        print(f"错误：{src_path} 下没有可处理的音频（支持 {sorted(INPUT_EXTS)}）", file=sys.stderr)
        return 2

    out_dir = Path(args.out) if args.out else (
        src_path.parent if src_path.is_file() else src_path
    )

    print(f"输入 {len(files)} 个文件 -> {out_dir}")
    print(f"目标  {args.target_sr} Hz / 单声道 / MP3"
          f"{' / 峰值 %.1f dBFS' % args.peak_db if not args.no_normalize and args.peak_db != 0 else ' / 不归一化'}")
    print("-" * 78)

    ok = skip = fail = 0
    for src in files:
        if src_path.is_dir():
            rel = src.relative_to(src_path).with_suffix(".mp3")
            dst = out_dir / rel
        else:
            dst = out_dir / (src.stem + ".mp3")
        try:
            r = convert_one(
                src, dst, args.target_sr, args.peak_db,
                not args.no_normalize and args.peak_db != 0,
                args.max_seconds, args.overwrite,
            )
        except Exception as exc:  # 单文件失败不影响批量
            fail += 1
            print(f"[FAIL] {src.name}: {exc}", file=sys.stderr)
            continue

        if r["status"] == "skip":
            skip += 1
            print(f"[SKIP] {src.name} -> {dst.name}（{r['note']}）")
            continue

        ok += 1
        gain = f"{r['gain_db']:+.1f} dB" if r["gain_db"] else "0 dB"
        print(f"[ OK ] {src.name} -> {dst.name}")
        print(f"       {r['orig_sr']} Hz -> {r['sr']} Hz | "
              f"{r['orig_duration']:.1f}s -> {r['duration']:.1f}s | "
              f"{r['channels']}ch | 增益 {gain} | {r['size_kb']:.0f} KB")

    print("-" * 78)
    print(f"完成：成功 {ok}，跳过 {skip}，失败 {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
