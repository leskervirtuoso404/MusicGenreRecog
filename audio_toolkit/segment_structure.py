"""歌曲结构识别工具：自动切分前奏 / 主歌 / 副歌 / 间奏 / 尾奏等段落。

技术路线（自相似矩阵 + Foote novelty + 层次聚类）：
    1. 特征    chroma_cens（12 维，对音色/动态鲁棒）用于衡量段落"是否同一段旋律"；
               MFCC（13 维）用于衡量编曲/音色差异，辅助聚类。
    2. 降采样  每 agg 帧取均值，把帧率从 ~43 fps 降到 ~5 fps，既省内存又贴合段落尺度
               （4 分钟歌曲从 1.1 万帧降到 1400 帧，自相似矩阵从 1GB 降到 8MB）。
    3. 自相似  recurrence_matrix(cens, mode="affinity", metric="cosine")
    4. 边界    用 Foote 棋盘核对角卷积得到 novelty 曲线，peak_pick 找突变点，
               再按最短段长约束剔除过密边界。
    5. 聚类    每段取 chroma+MFCC 均值 -> 标准化 -> 层次聚类成 k 类，
               得到 A/B/C 等相似类别，再按"重复次数 + 能量"启发式推断功能名。

用法：
    python audio_toolkit/segment_structure.py song.flac
    python audio_toolkit/segment_structure.py song.flac --min-segment 6 --json seg.json
    python audio_toolkit/segment_structure.py song.flac --plot seg.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np


# ---------------------------------------------------------------- 特征与降采样

def load_audio(path: Path, sr: int, max_seconds: float) -> np.ndarray:
    y, _ = librosa.load(str(path), sr=sr, mono=True, duration=max_seconds or None)
    if y.size == 0:
        raise ValueError("音频为空或无法解码")
    return y


def block_mean(X: np.ndarray, agg: int) -> np.ndarray:
    """沿时间轴每 agg 帧取均值，降低帧率。X: (dim, frames)。"""
    if agg <= 1:
        return X
    n = X.shape[1] // agg
    if n < 1:
        return X
    return X[:, : n * agg].reshape(X.shape[0], n, agg).mean(axis=2)


def extract_features(y: np.ndarray, sr: int, hop: int, agg: int):
    """返回 (chroma 块特征, mfcc 块特征, 每块时长秒)。"""
    tuning = float(librosa.estimate_tuning(y=y, sr=sr))
    # CENS：对和弦/旋律的长期统计，抑制配器与力度差异，适合跨段重复检测
    chroma = librosa.feature.chroma_cens(y=y, sr=sr, hop_length=hop, tuning=tuning)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, hop_length=hop, n_mfcc=13)

    chroma_b = block_mean(chroma, agg)
    mfcc_b = block_mean(mfcc, agg)

    frames = min(chroma_b.shape[1], mfcc_b.shape[1])
    frame_seconds = hop * agg / sr
    return chroma_b[:, :frames], mfcc_b[:, :frames], frame_seconds


# ---------------------------------------------------------------- 边界检测

def checkerboard_kernel(size: int) -> np.ndarray:
    """Foote 棋盘核：块内相似为正、块间相似为负。size 必须为偶数。"""
    half = size // 2
    window = np.hanning(half)
    block = np.outer(window, window)
    return np.block([[block, -block], [-block, block]])


def foote_novelty(R: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """沿自相似矩阵对角线滑动棋盘核，得到结构突变强度曲线。"""
    half = kernel.shape[0] // 2
    n = R.shape[0]
    novelty = np.zeros(n, dtype=np.float32)
    for t in range(half, n - half):
        patch = R[t - half: t + half, t - half: t + half]
        novelty[t] = float(np.sum(patch * kernel))
    return novelty


def refine_boundaries(frames: list[int], novelty: np.ndarray,
                      total: int, min_frames: int) -> list[int]:
    """反复删除"最短段两侧较弱的边界"，直到所有段都长于 min_frames。"""
    keep = sorted({int(f) for f in frames if 0 < int(f) < total})
    while keep:
        pts = [0] + keep + [total]
        lengths = np.diff(pts)
        if lengths.min() >= min_frames:
            break
        k = int(np.argmin(lengths))          # 最短段：pts[k] ~ pts[k+1]
        candidates = []
        if k >= 1:
            candidates.append(keep[k - 1])   # 该段左边界
        if k <= len(keep) - 1:
            candidates.append(keep[k])       # 该段右边界
        if not candidates:
            break
        weakest = min(candidates, key=lambda b: novelty[b])
        keep.remove(weakest)
    return keep


# ---------------------------------------------------------------- 段落聚类

def cluster_segments(seg_feats: np.ndarray, n_clusters: int) -> np.ndarray:
    """把各段特征聚成 n_clusters 类，返回每段的类别编号（按首次出现重排为 0,1,2...）。"""
    from sklearn.cluster import AgglomerativeClustering

    n = seg_feats.shape[0]
    n_clusters = max(1, min(n_clusters, n))
    if n == 1 or n_clusters == 1:
        return np.zeros(n, dtype=int)

    # 逐维标准化后再 L2 归一化，消除 MFCC 与 chroma 的量纲差异
    mu = seg_feats.mean(axis=0)
    sd = seg_feats.std(axis=0) + 1e-9
    Z = (seg_feats - mu) / sd
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)

    # 余弦距离 + 平均连接：允许不相邻的段落归为一类（不约束时间连续性）
    model = AgglomerativeClustering(
        n_clusters=n_clusters, metric="cosine", linkage="average"
    )
    raw = model.fit_predict(Z)

    # 按"首次出现顺序"重排成 A, B, C...
    order: dict[int, int] = {}
    for label in raw:
        if label not in order:
            order[label] = len(order)
    return np.array([order[int(v)] for v in raw], dtype=int)


def merge_adjacent(segments: list[dict]) -> list[dict]:
    """合并相邻且同类的段落，消除同一段落被切碎的情况（如 D D）。"""
    merged: list[dict] = []
    for s in segments:
        if merged and merged[-1]["cluster"] == s["cluster"]:
            last = merged[-1]
            w1, w2 = last["duration"], s["duration"]
            # 时长加权把分段能量合回一段（dB -> 功率 -> dB）
            power = (10 ** (last["rms_db"] / 10) * w1 + 10 ** (s["rms_db"] / 10) * w2) / (w1 + w2)
            last["end"] = s["end"]
            last["duration"] = round(last["end"] - last["start"], 2)
            last["rms_db"] = round(10.0 * np.log10(power + 1e-12), 1)
        else:
            merged.append(dict(s))
    return merged


def guess_roles(segments: list[dict], total_seconds: float) -> None:
    """按重复次数 + 平均能量，启发式推断段落的音乐功能名（就地写入 role 字段）。"""
    n = len(segments)
    if n == 1:
        segments[0]["role"] = "全曲（未检测到结构变化）"
        return

    stats: dict[int, dict] = {}
    for s in segments:
        st = stats.setdefault(s["cluster"], {"count": 0, "dur": 0.0, "rms": []})
        st["count"] += 1
        st["dur"] += s["duration"]
        st["rms"].append(s["rms_db"])
    for st in stats.values():
        st["mean_rms"] = float(np.mean(st["rms"]))

    # 全曲平均能量（按时长加权，dB -> 功率）
    power = sum(10 ** (s["rms_db"] / 10) * s["duration"] for s in segments)
    dur = sum(s["duration"] for s in segments) or 1.0
    song_db = 10.0 * np.log10(power / dur + 1e-12)

    # 副歌：重复次数最多的类别中能量最高者；主歌：其余重复类别中总时长最长者
    repeated = [c for c, st in stats.items() if st["count"] >= 2]
    chorus = (max(repeated, key=lambda c: (stats[c]["count"], stats[c]["mean_rms"]))
              if repeated else None)
    others = [c for c in repeated if c != chorus]
    verse = (max(others, key=lambda c: (stats[c]["dur"], stats[c]["mean_rms"]))
             if others else None)

    short = 0.25 * total_seconds
    for i, s in enumerate(segments):
        c = s["cluster"]
        if i == 0 and s["duration"] <= short and s["rms_db"] <= song_db - 2.0:
            role = "前奏"
        elif i == n - 1 and s["duration"] <= short and s["rms_db"] <= song_db - 2.0:
            role = "尾奏"
        elif c == chorus:
            role = "副歌"
        elif c == verse:
            role = "主歌"
        elif stats[c]["count"] >= 2:
            role = "重复段落"
        elif i == 0:
            role = "前奏（候选）" if s["duration"] <= 0.3 * total_seconds else "独有段落"
        elif i == n - 1:
            role = "尾奏（候选）" if s["duration"] <= 0.3 * total_seconds else "独有段落"
        else:
            role = "间奏/桥段（候选）"
        s["role"] = role


# ---------------------------------------------------------------- 主流程

def analyze(path: Path | None, sr: int, hop: int, agg: int, min_segment: float,
            n_clusters: int, kernel_size: int, max_seconds: float,
            plot_path: str | None = None, merge: bool = False,
            y: np.ndarray | None = None) -> dict:
    # y 可由调用方预先解码（同一首歌还要做别的分析时，避免重复整曲解码）
    if y is None:
        y = load_audio(path, sr, max_seconds)
    total = len(y) / sr
    if total < 10.0:
        raise ValueError(f"音频过短（{total:.1f}s），结构识别建议至少 30 秒")

    chroma_b, mfcc_b, frame_seconds = extract_features(y, sr, hop, agg)
    n_frames = chroma_b.shape[1]
    if n_frames < 16:
        raise ValueError("有效帧数过少，无法构建自相似矩阵")

    # 1) 自相似矩阵（affinity 模式，值域 [0,1]，对角线置 0 避免自相似偏置）
    R = librosa.segment.recurrence_matrix(
        chroma_b, mode="affinity", sym=True, metric="cosine", self=False
    )

    # 2) Foote novelty + 平滑 + 峰值挑选
    kernel_size = min(kernel_size, (n_frames // 2) * 2)
    kernel = checkerboard_kernel(max(8, kernel_size))
    novelty = foote_novelty(R, kernel)
    novelty = (novelty - novelty.mean()) / (novelty.std() + 1e-9)
    novelty = np.convolve(novelty, np.ones(3) / 3, mode="same")

    min_frames = max(1, int(round(min_segment / frame_seconds)))
    pre = max(1, min_frames // 2)
    peaks = librosa.util.peak_pick(
        novelty, pre_max=pre, post_max=pre, pre_avg=pre, post_avg=pre,
        delta=0.4, wait=min_frames,
    )
    bounds = refine_boundaries(list(peaks), novelty, n_frames, min_frames)
    edges = [0] + bounds + [n_frames]

    # 3) 逐段特征 -> 聚类
    seg_raw = []
    for a, b in zip(edges[:-1], edges[1:]):
        ch = chroma_b[:, a:b].mean(axis=1)
        mf = mfcc_b[:, a:b].mean(axis=1)
        t0, t1 = a * frame_seconds, b * frame_seconds
        s0, s1 = int(t0 * sr), int(min(t1 * sr, len(y)))
        rms = float(np.sqrt(np.mean(y[s0:s1] ** 2))) if s1 > s0 else 0.0
        seg_raw.append({
            "start": round(t0, 2),
            "end": round(min(t1, total), 2),
            "duration": round(min(t1, total) - t0, 2),
            "rms_db": round(20.0 * np.log10(rms + 1e-9), 1),
            "_feat": np.concatenate([ch, mf]),
        })

    feats = np.vstack([s.pop("_feat") for s in seg_raw])
    labels = cluster_segments(feats, n_clusters)
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for s, lab in zip(seg_raw, labels):
        s["cluster"] = int(lab)
        s["label"] = letters[lab % len(letters)]

    if merge:
        seg_raw = merge_adjacent(seg_raw)

    guess_roles(seg_raw, total)

    # 4) 类别汇总
    clusters = {}
    for s in seg_raw:
        c = clusters.setdefault(s["label"], {
            "label": s["label"], "count": 0, "total_duration": 0.0, "rms": [], "role": s["role"],
        })
        c["count"] += 1
        c["total_duration"] += s["duration"]
        c["rms"].append(s["rms_db"])
    for c in clusters.values():
        c["mean_rms_db"] = round(float(np.mean(c["rms"])), 1)
        c.pop("rms")
        c["total_duration"] = round(c["total_duration"], 1)
        c["ratio"] = round(c["total_duration"] / total, 3)

    result = {
        "file": str(path),
        "duration": round(total, 2),
        "features": {"chroma": "chroma_cens", "mfcc": 13, "frame_seconds": round(frame_seconds, 3)},
        "n_segments": len(seg_raw),
        "n_clusters": len(clusters),
        "sequence": " ".join(s["label"] for s in seg_raw),
        "segments": seg_raw,
        "clusters": list(clusters.values()),
        "config": {
            "sr": sr, "hop": hop, "agg": agg, "min_segment": min_segment,
            "n_clusters": n_clusters, "kernel_size": kernel_size,
        },
    }

    if plot_path:
        save_plot(plot_path, novelty, frame_seconds, total, seg_raw)

    return result


def save_plot(path: str, novelty: np.ndarray, frame_seconds: float,
              total: float, segments: list[dict]) -> None:
    """把 novelty 曲线与段落划分画成图（英文标签，避免字体缺失）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 3.2), dpi=140)
    t = np.arange(novelty.size) * frame_seconds
    ax.plot(t, novelty, lw=0.8, color="#4C72B0", label="novelty")
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, s in enumerate(segments):
        ax.axvline(s["start"], color="#888", lw=0.6, ls="--")
        ax.axvspan(s["start"], s["end"], color=colors[s["cluster"] % 10], alpha=0.14)
        mid = (s["start"] + s["end"]) / 2
        ax.text(mid, 0.92, s["label"], ha="center", va="top", fontsize=8,
                transform=ax.get_xaxis_transform())
    ax.axvline(total, color="#888", lw=0.6, ls="--")
    ax.set_xlim(0, total)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("novelty")
    ax.set_title("Structure segmentation")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def fmt_time(sec: float) -> str:
    m, s = divmod(int(round(sec)), 60)
    return f"{m:02d}:{s:02d}"


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="自动识别歌曲结构（前奏/主歌/副歌/间奏/尾奏）")
    ap.add_argument("audio", help="音频文件路径（wav / flac / mp3 均可）")
    ap.add_argument("--sr", type=int, default=22050, help="分析采样率，默认 22050")
    ap.add_argument("--hop", type=int, default=512, help="帧移，默认 512")
    ap.add_argument("--agg", type=int, default=8,
                    help="时间降采样倍数，默认 8（约 0.19s 一帧）")
    ap.add_argument("--min-segment", type=float, default=8.0,
                    help="最短段落时长（秒），默认 8")
    ap.add_argument("--clusters", type=int, default=6,
                    help="段落类别数（主歌/副歌/间奏等），默认 6，可按需增减")
    ap.add_argument("--kernel-size", type=int, default=64,
                    help="Foote 棋盘核尺寸（帧），默认 64，约 12 秒")
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help="仅分析前 N 秒，0 表示全长（默认）")
    ap.add_argument("--json", default=None, help="把结果写入 JSON 文件")
    ap.add_argument("--plot", default=None, help="把 novelty 与段落划分保存为 PNG")
    ap.add_argument("--merge", action="store_true",
                    help="合并相邻同类别段落，输出更精简")
    args = ap.parse_args(argv)

    path = Path(args.audio)
    if not path.exists():
        print(f"错误：找不到文件 {path}", file=sys.stderr)
        return 2

    try:
        r = analyze(
            path, args.sr, args.hop, max(1, args.agg), args.min_segment,
            args.clusters, args.kernel_size, args.max_seconds, args.plot,
            merge=args.merge,
        )
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    print(f"文件      {r['file']}")
    print(f"时长      {r['duration']:.1f}s @ {r['config']['sr']} Hz"
          f"（帧步 {r['features']['frame_seconds']}s）")
    print(f"结构      {r['n_segments']} 段 / {r['n_clusters']} 类   序列 {r['sequence']}")
    print("-" * 74)
    print(f"{'#':>2}  {'时间':<15} {'时长':>6}  {'类':<4}{'功能（启发式）':<14}{'能量':>8}")
    for i, s in enumerate(r["segments"], 1):
        span = f"{fmt_time(s['start'])}-{fmt_time(s['end'])}"
        print(f"{i:>2}  {span:<15} {s['duration']:>5.1f}s  "
              f"{s['label']:<4}{s['role']:<14}{s['rms_db']:>6.1f} dB")
    print("-" * 74)
    print("相似类别汇总：")
    for c in sorted(r["clusters"], key=lambda x: x["label"]):
        print(f"  {c['label']}  出现 {c['count']} 次  "
              f"总长 {c['total_duration']:>6.1f}s（{c['ratio'] * 100:4.1f}%）  "
              f"平均能量 {c['mean_rms_db']:>5.1f} dB  主要功能 {c['role']}")
    print("\n注：A/B/C 为算法聚类（可信），前奏/主歌/副歌等为按重复次数与能量推断，需人工复核。")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已写入 {out}")
    if args.plot:
        print(f"结构图已写入 {args.plot}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
