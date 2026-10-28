"""扫描 GTZAN 与 FMA medium，生成统一清单 CSV。

统一清单的作用：把两个结构完全不同的数据集（FMA 靠 tracks.csv 索引，GTZAN 靠目录名）
收敛成同一张表，后续特征缓存、训练、评估、推理都只读这张表。

划分方式：
  - FMA medium: 使用官方 set.split（training/validation/test）。
                官方子集 small(8000) 与 medium(17000) 互不重叠，合并后共 25000 首。
  - GTZAN     : 无官方划分，按标签分层做 5 折交叉验证（fold0..fold4），
                同一"艺术家"的多首曲目无法去重（GTZAN 未提供艺术家信息），
                报告里必须披露这一点，指标会偏乐观。

输出列：
  uid        全局唯一 id
  dataset    fma_medium / gtzan
  path       相对项目根的 posix 路径
  label      原始标签（FMA 用 track.genre_top，GTZAN 用目录名）
  label_norm 跨数据集归一化标签（仅 3 类共有：hiphop/pop/rock，其余为空）
  split      FMA: training/validation/test；GTZAN: fold0..fold4
  source_id  原始标识（FMA 的 track_id / GTZAN 的文件名主干）
  duration   时长（秒）
  readable   是否可正常解码
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.common.audio import probe
from src.common.config import Config, load_config

# GTZAN 与 FMA medium(genre_top) 归一化后共有这 3 类
LABEL_ALIASES = {
    "Hip-Hop": "hiphop",
    "hiphop": "hiphop",
    "Pop": "pop",
    "pop": "pop",
    "Rock": "rock",
    "rock": "rock",
}

GTZAN_FOLDS = 5

COLUMNS = [
    "uid",
    "dataset",
    "path",
    "label",
    "label_norm",
    "split",
    "source_id",
    "duration",
    "readable",
]


def _rel(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root).as_posix()


def _scan_fma(cfg: Config, do_probe: bool) -> list[dict]:
    tracks_csv = cfg.path("fma_tracks")
    audio_root = cfg.path("fma_audio")
    if not tracks_csv.exists():
        sys.exit(f"缺少 FMA 元数据: {tracks_csv}")
    if not audio_root.is_dir():
        sys.exit(f"缺少 FMA 音频目录: {audio_root}")

    df = pd.read_csv(tracks_csv, header=[0, 1], index_col=0, low_memory=False)
    # FMA 官方子集互不重叠：small(8000) + medium(17000) = 25000 首，两者都有官方 split
    df = df[df[("set", "subset")].isin(("small", "medium"))]

    rows: list[dict] = []
    missing = 0
    for track_id, rec in df.iterrows():
        tid = int(track_id)
        rel = Path(f"{tid // 1000:03d}") / f"{tid:06d}.mp3"
        path = audio_root / rel
        if not path.exists():
            missing += 1
            continue

        label = rec[("track", "genre_top")]
        duration, readable = probe(path) if do_probe else (float("nan"), True)
        rows.append(
            {
                "uid": f"fma_{tid:06d}",
                "dataset": "fma_medium",
                "path": _rel(path, cfg.root),
                "label": label if isinstance(label, str) else "",
                "label_norm": LABEL_ALIASES.get(label, "") if isinstance(label, str) else "",
                "split": str(rec[("set", "split")]),
                "source_id": f"{tid:06d}",
                "duration": duration,
                "readable": readable,
            }
        )

    if missing:
        print(f"[清单] 警告：tracks.csv 中 {missing} 首 small/medium 曲目在磁盘上不存在，已跳过")
    return rows


def _scan_gtzan(cfg: Config, seed: int, do_probe: bool) -> list[dict]:
    audio_root = cfg.path("gtzan_audio")
    if not audio_root.is_dir():
        sys.exit(f"缺少 GTZAN 目录: {audio_root}")

    rows: list[dict] = []
    for genre_dir in sorted(p for p in audio_root.iterdir() if p.is_dir()):
        label = genre_dir.name
        for wav in sorted(genre_dir.glob("*.wav")):
            duration, readable = probe(wav) if do_probe else (float("nan"), True)
            rows.append(
                {
                    "uid": f"gtzan_{label}_{wav.stem.split('.')[-1]}",
                    "dataset": "gtzan",
                    "path": _rel(wav, cfg.root),
                    "label": label,
                    "label_norm": LABEL_ALIASES.get(label, ""),
                    "split": "",
                    "source_id": wav.stem,
                    "duration": duration,
                    "readable": readable,
                }
            )

    # 仅在可解码的样本上做分层 5 折，避免损坏文件让某一折少样本
    usable = [r for r in rows if r["readable"]]
    labels = [r["label"] for r in usable]
    skf = StratifiedKFold(n_splits=GTZAN_FOLDS, shuffle=True, random_state=seed)
    for fold, (_, val_idx) in enumerate(skf.split(usable, labels)):
        for i in val_idx:
            usable[i]["split"] = f"fold{fold}"
    return rows


def build_manifest(cfg: Config, do_probe: bool = True) -> pd.DataFrame:
    rows = _scan_fma(cfg, do_probe) + _scan_gtzan(cfg, cfg.seed, do_probe)
    return pd.DataFrame(rows, columns=COLUMNS)


def summarize(df: pd.DataFrame) -> str:
    lines = [f"总计 {len(df)} 首，其中不可解码 {int((~df['readable']).sum())} 首"]
    for dataset, part in df.groupby("dataset"):
        lines.append(f"\n[{dataset}] {len(part)} 首")
        lines.append(f"  按 split: {part['split'].value_counts().sort_index().to_dict()}")
        counts = part["label"].value_counts().sort_index()
        lines.append(f"  按 label({len(counts)} 类): {counts.to_dict()}")
        norm = part.loc[part["label_norm"] != "", "label_norm"].value_counts().sort_index()
        lines.append(f"  归一化后共有类: {norm.to_dict()}")
        bad = part[~part["readable"]]
        for _, r in bad.iterrows():
            lines.append(f"  不可解码: {r['path']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生成 GTZAN + FMA medium 统一清单")
    ap.add_argument("--config", default=None, help="配置文件路径，默认 configs/default.yaml")
    ap.add_argument("--out", default=None, help="输出 CSV，默认 <runs>/manifest.csv")
    ap.add_argument("--no-probe", action="store_true",
                    help="跳过可解码性探测（更快，但清单里不含时长/可读性）")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    out = Path(args.out).resolve() if args.out else (cfg.path("runs") / "manifest.csv")

    df = build_manifest(cfg, do_probe=not args.no_probe)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"[清单] 写入 {out}（{len(df)} 行）")
    print(summarize(df))
    return 0
