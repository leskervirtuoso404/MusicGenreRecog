"""M4：跨数据集迁移实验。

只用 GTZAN 与 FMA medium 归一化后共有的 3 类（hiphop / pop / rock）：
在一个数据集上训练，直接拿到另一个数据集上评估，用来回答
"模型学到的是流派，还是数据集的录音风格"。随机猜测参考线为 33.3%。

用法：
    python -m src.cli transfer                       # 默认 FMA medium -> GTZAN
    python -m src.cli transfer --direction gtzan2fma
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.common.cache import load_features
from src.common.config import Config, load_config
from src.common.manifest import LABEL_ALIASES
from src.common.metrics import (
    aggregate_by_track,
    evaluate,
    format_report,
    save_confusion,
    save_json,
)
from src.ml.baseline import make_model, scores_of

SHARED = ("hiphop", "pop", "rock")


def run_transfer(
    cfg: Config, df: pd.DataFrame, kind: str, model_name: str, direction: str
) -> dict:
    train_ds, test_ds = ("fma_medium", "gtzan") if direction == "fma2gtzan" else ("gtzan", "fma_medium")

    rows = df[df["label_norm"].isin(SHARED)].copy()
    if rows.empty:
        sys.exit("清单里没有归一化后的共有类样本，请确认 manifest 的 label_norm 列")

    X, meta = load_features(cfg, rows, kind=kind)
    meta = meta.copy()
    meta["label_norm"] = meta["label"].map(lambda v: LABEL_ALIASES.get(v))

    le = LabelEncoder().fit(list(SHARED))  # 固定类别顺序，便于和 33.3% 参考线比较
    n_classes = len(le.classes_)

    src = (meta["dataset"] == train_ds).values
    tgt = (meta["dataset"] == test_ds).values
    if src.sum() == 0 or tgt.sum() == 0:
        sys.exit(f"缺少 {train_ds} 或 {test_ds} 的可用样本")

    y_src = le.transform(meta.loc[src, "label_norm"].values)
    model = make_model(model_name, cfg.seed)
    model.fit(X[src], y_src)

    uids, sc = aggregate_by_track(
        scores_of(model, X[tgt], n_classes), list(meta.loc[tgt, "uid"].values)
    )
    truth = dict(zip(meta.loc[tgt, "uid"].values, meta.loc[tgt, "label_norm"].values))
    y_true = np.array([truth[u] for u in uids])
    y_pred = le.inverse_transform(sc.argmax(axis=1))

    result = evaluate(y_true, y_pred, sc, list(le.classes_))
    result["direction"] = direction
    result["train_dataset"] = train_ds
    result["test_dataset"] = test_ds
    result["train_tracks"] = int(meta.loc[src, "uid"].nunique())
    result["random_baseline"] = 1.0 / n_classes

    reports = cfg.path("runs") / "reports"
    save_confusion(
        y_true, y_pred, list(le.classes_),
        reports / f"transfer_{kind}_{model_name}_{direction}.png",
        f"跨数据集迁移 {train_ds} -> {test_ds} / {kind}+{model_name}",
    )
    save_json(result, reports / f"transfer_{kind}_{model_name}_{direction}.json",
              extra_note="只用 GTZAN 与 FMA medium 共有的 3 类；两数据集录音条件与曲风分布不同，"
                         "GTZAN 又未提供艺术家信息，跨集指标应低于同集指标")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M4：跨数据集迁移实验（3 共有类）")
    ap.add_argument("--config", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--kind", default="handcrafted")
    ap.add_argument("--model", default="svm", choices=("svm", "hgb", "logreg"))
    ap.add_argument("--direction", default="fma2gtzan", choices=("fma2gtzan", "gtzan2fma"))
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    manifest = Path(args.manifest).resolve() if args.manifest else (cfg.path("runs") / "manifest.csv")
    if not manifest.exists():
        sys.exit(f"找不到清单 {manifest}，请先运行 build-manifest")

    df = pd.read_csv(manifest)
    res = run_transfer(cfg, df, args.kind, args.model, args.direction)
    print(format_report(res, f"迁移 {res['train_dataset']} -> {res['test_dataset']} / {args.kind}+{args.model}"))
    print(f"训练曲目 {res['train_tracks']} 首；随机参考线 {res['random_baseline']:.3f}")
    return 0
