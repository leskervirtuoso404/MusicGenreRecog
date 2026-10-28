"""批量特征缓存：读统一清单 -> 逐首提取 -> 落盘 .npy。

缓存按 uid 命名，重复运行会自动跳过已算好的文件（可断点续跑）。
失败（损坏文件等）会记录到 <out_dir>/_failed.csv，不中断整体流程。
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.audio import load
from src.common.config import Config, load_config
from src.common.features import segment_features

KINDS = ("handcrafted",)


def _worker(rel_path: str, out_file: str, cfg: Config) -> tuple[str, int, str]:
    """在子进程中提取单首歌曲的特征。返回 (uid, 切片数, 错误信息)。"""
    uid = Path(out_file).stem
    out = Path(out_file)
    if out.exists():
        return uid, int(np.load(out, mmap_mode="r").shape[0]), ""

    y = load(
        cfg.root / rel_path,
        sr=cfg["audio.sample_rate"],
        max_seconds=cfg["audio.clip_seconds"],
    )
    if y is None:
        return uid, 0, "解码失败"

    try:
        feats = segment_features(y, cfg["audio.sample_rate"], cfg)
    except Exception as e:  # librosa 对个别文件可能抛异常
        return uid, 0, f"{type(e).__name__}: {e}"

    if feats.shape[0] == 0:
        return uid, 0, "音频过短，无法切出切片"

    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, feats)
    return uid, int(feats.shape[0]), ""


def cache_features(
    cfg: Config,
    df: pd.DataFrame,
    kind: str = "handcrafted",
    jobs: int | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    out_dir = cfg.path("runs") / "features" / kind
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = df[df["readable"]].copy()
    if limit:
        rows = rows.head(limit)

    tasks = [
        (r["path"], str(out_dir / r["dataset"] / f"{r['uid']}.npy"), cfg)
        for _, r in rows.iterrows()
    ]
    jobs = jobs or max((os.cpu_count() or 4) - 1, 1)

    failures: list[dict] = []
    done = 0
    try:
        from tqdm import tqdm
    except ImportError:  # tqdm 缺失也要能跑
        tqdm = None

    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futures = [ex.submit(_worker, *t) for t in tasks]
        it = as_completed(futures)
        if tqdm:
            it = tqdm(it, total=len(futures), desc=f"[特征] {kind}", ncols=90)
        for fut in it:
            uid, n_seg, err = fut.result()
            done += 1
            if err:
                failures.append({"uid": uid, "error": err})

    fail_df = pd.DataFrame(failures, columns=["uid", "error"])
    fail_path = out_dir / "_failed.csv"
    fail_df.to_csv(fail_path, index=False, quoting=csv.QUOTE_MINIMAL)

    print(f"[特征] 处理 {len(tasks)} 首，失败 {len(failures)} 首 -> {out_dir}")
    if not fail_df.empty:
        print(f"[特征] 失败明细见 {fail_path}")
        print(fail_df.head(10).to_string(index=False))
    return fail_df


def load_features(cfg: Config, df: pd.DataFrame, kind: str = "handcrafted"):
    """读回缓存，返回 (X, meta)。

    X 形状 (n_segment, n_dim)；meta 与 X 逐行对应，含 uid/label/split/dataset，
    以便把切片级预测聚合回曲目级。
    """
    root = cfg.path("runs") / "features" / kind

    chunks: list[np.ndarray] = []
    uids: list[str] = []
    labels: list[str] = []
    splits: list[str] = []
    datasets: list[str] = []

    for _, r in df.iterrows():
        path = root / r["dataset"] / f"{r['uid']}.npy"
        if not path.exists():
            continue
        feats = np.load(path)
        if feats.ndim != 2 or feats.shape[0] == 0:
            continue
        chunks.append(feats)
        uids.extend([r["uid"]] * feats.shape[0])
        labels.extend([r["label"]] * feats.shape[0])
        splits.extend([r["split"]] * feats.shape[0])
        datasets.extend([r["dataset"]] * feats.shape[0])

    if not chunks:
        raise RuntimeError(f"没有任何可用缓存，请先运行 cache-features（kind={kind}）")

    X = np.concatenate(chunks, axis=0).astype(np.float32)
    meta = pd.DataFrame({"uid": uids, "label": labels, "split": splits, "dataset": datasets})
    return X, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="批量提取并缓存音频特征")
    ap.add_argument("--config", default=None)
    ap.add_argument("--manifest", default=None, help="清单 CSV，默认 <runs>/manifest.csv")
    ap.add_argument("--kind", default="handcrafted", choices=KINDS)
    ap.add_argument("--jobs", type=int, default=None, help="并行进程数，默认 CPU 核数-1")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 首（调试用）")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    manifest = Path(args.manifest).resolve() if args.manifest else (cfg.path("runs") / "manifest.csv")
    if not manifest.exists():
        sys.exit(f"找不到清单 {manifest}，请先运行 build-manifest")

    df = pd.read_csv(manifest)
    cache_features(cfg, df, kind=args.kind, jobs=args.jobs, limit=args.limit)
    return 0
