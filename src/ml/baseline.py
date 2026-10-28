"""路线 A：librosa 手工特征 + 经典分类器（SVM / GBDT）。

两个基准：
  FMA medium: 官方划分。先在 validation 上做模型选择，再用 training+validation 重训，报告 test。
  GTZAN     : 无官方划分，用清单里预置的分层 5 折（fold0..fold4），报告各折与汇总。

统一口径：切片级训练与打分 -> 按曲目平均 -> 曲目级 argmax。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from src.common.cache import load_features
from src.common.config import Config, load_config
from src.common.metrics import (
    aggregate_by_track,
    evaluate,
    format_report,
    save_confusion,
    save_json,
    softmax,
)
from src.ml.embedding import parse_kind

GTZAN_FOLDS = 5


def make_model(name: str, seed: int):
    if name == "svm":
        return make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=10.0, gamma="scale", cache_size=1024, class_weight="balanced"),
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=400,
            learning_rate=0.1,
            max_leaf_nodes=31,
            early_stopping=False,
            random_state=seed,
        )
    if name == "logreg":
        # 路线 C 的轻量分类头：直接吃预训练 embedding
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced"),
        )
    if name == "mlp":
        # 路线 C 的升级分类头：非线性，配合 early_stopping 防过拟合
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(512, 256),
                activation="relu",
                alpha=1e-4,
                batch_size=512,
                learning_rate_init=1e-3,
                early_stopping=True,
                n_iter_no_change=10,
                max_iter=200,
                random_state=seed,
            ),
        )
    raise ValueError(f"未知模型: {name}")


def balanced_sample_weight(y: np.ndarray) -> np.ndarray:
    """按类别频率倒数加权，给不支持 class_weight 的模型（HGB）用。"""
    classes, counts = np.unique(y, return_counts=True)
    freq = dict(zip(classes, counts))
    n_classes = len(classes)
    return np.array([len(y) / (n_classes * freq[c]) for c in y], dtype=np.float64)


def fit_model(model, X: np.ndarray, y: np.ndarray) -> None:
    """统一拟合入口：HGB 显式传平衡权重，其余模型靠自身 class_weight。"""
    if isinstance(model, HistGradientBoostingClassifier):
        model.fit(X, y, sample_weight=balanced_sample_weight(y))
    else:
        model.fit(X, y)


def scores_of(model, X: np.ndarray, n_classes: int) -> np.ndarray:
    """统一取 (n_sample, n_classes) 的概率/得分矩阵。"""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        classes = np.asarray(model.classes_)
    else:
        proba = softmax(model.decision_function(X))
        classes = np.asarray(model.classes_)

    if proba.shape[1] == n_classes:
        return proba
    full = np.zeros((X.shape[0], n_classes), dtype=np.float64)
    full[:, classes] = proba
    return full


def track_level(model, X: np.ndarray, uids: np.ndarray, n_classes: int) -> tuple[list[str], np.ndarray]:
    return aggregate_by_track(scores_of(model, X, n_classes), list(uids))


def _label_encoder(y_all: np.ndarray) -> LabelEncoder:
    return LabelEncoder().fit(np.unique(y_all))


def _align(y_true_uids: list[str], y_te: np.ndarray, uids_te: np.ndarray) -> np.ndarray:
    mapping = dict(zip(uids_te, y_te))
    return np.array([mapping[u] for u in y_true_uids])


def run_fma(
    cfg: Config, model_name: str, X: np.ndarray, meta: pd.DataFrame, prefix: str = "baseline"
) -> dict:
    le = _label_encoder(meta["label"].values)
    n_classes = len(le.classes_)

    y = le.transform(meta["label"].values)
    splits = meta["split"].values

    tr = splits == "training"
    va = splits == "validation"
    te = splits == "test"

    model = make_model(model_name, cfg.seed)
    fit_model(model, X[tr], y[tr])

    uids_va, sc_va = track_level(model, X[va], meta["uid"].values[va], n_classes)
    y_true_va = _align(uids_va, y[va], meta["uid"].values[va])
    acc_va = float((sc_va.argmax(axis=1) == y_true_va).mean())
    print(f"[FMA] validation 准确率（模型选择用）= {acc_va:.4f}")

    # 用 training + validation 重训，报告 test
    trva = tr | va
    model = make_model(model_name, cfg.seed)
    fit_model(model, X[trva], y[trva])

    uids_te, sc_te = track_level(model, X[te], meta["uid"].values[te], n_classes)
    y_true = le.inverse_transform(_align(uids_te, y[te], meta["uid"].values[te]))
    y_pred = le.inverse_transform(sc_te.argmax(axis=1))

    result = evaluate(y_true, y_pred, sc_te, list(le.classes_))
    result["validation_accuracy"] = acc_va
    result["train_segments"] = int(trva.sum())
    result["test_segments"] = int(te.sum())

    reports = cfg.path("runs") / "reports"
    save_confusion(
        y_true, y_pred, list(le.classes_),
        reports / f"confusion_fma_{prefix}_{model_name}.png",
        f"FMA medium / {prefix} / {model_name} / test",
    )
    save_json(result, reports / f"{prefix}_fma_{model_name}.json",
              extra_note="FMA medium（官方 small+medium 子集，25000 首）官方划分；切片级训练、曲目级评估")
    return result


def run_gtzan(
    cfg: Config, model_name: str, X: np.ndarray, meta: pd.DataFrame, prefix: str = "baseline"
) -> dict:
    le = _label_encoder(meta["label"].values)
    n_classes = len(le.classes_)
    y = le.transform(meta["label"].values)
    folds = meta["split"].values

    fold_results = []
    pooled_true: list[str] = []
    pooled_pred: list[str] = []

    for k in range(GTZAN_FOLDS):
        test_mask = folds == f"fold{k}"
        train_mask = ~test_mask
        model = make_model(model_name, cfg.seed)
        fit_model(model, X[train_mask], y[train_mask])

        uids_te, sc_te = track_level(model, X[test_mask], meta["uid"].values[test_mask], n_classes)
        y_true = le.inverse_transform(_align(uids_te, y[test_mask], meta["uid"].values[test_mask]))
        y_pred = le.inverse_transform(sc_te.argmax(axis=1))

        res = evaluate(y_true, y_pred, sc_te, list(le.classes_))
        fold_results.append(res)
        pooled_true.extend(y_true.tolist())
        pooled_pred.extend(y_pred.tolist())
        print(f"[GTZAN] fold{k}: acc={res['accuracy']:.4f}  macroF1={res['macro_f1']:.4f}  n={res['n_tracks']}")

    pooled_true = np.array(pooled_true)
    pooled_pred = np.array(pooled_pred)
    pooled = evaluate(pooled_true, pooled_pred, None, list(le.classes_))

    result = {
        "folds": fold_results,
        "accuracy_mean": float(np.mean([r["accuracy"] for r in fold_results])),
        "accuracy_std": float(np.std([r["accuracy"] for r in fold_results])),
        "macro_f1_mean": float(np.mean([r["macro_f1"] for r in fold_results])),
        "macro_f1_std": float(np.std([r["macro_f1"] for r in fold_results])),
        "pooled": pooled,
    }

    reports = cfg.path("runs") / "reports"
    save_confusion(
        pooled_true, pooled_pred, list(le.classes_),
        reports / f"confusion_gtzan_{prefix}_{model_name}.png",
        f"GTZAN / {prefix} / {model_name} / 5 折汇总",
    )
    save_json(result, reports / f"{prefix}_gtzan_{model_name}.json",
              extra_note="GTZAN 分层 5 折交叉验证；GTZAN 无官方划分且未提供艺术家信息，"
                         "同一艺术家的多首曲目可能跨折，指标偏乐观，需在报告中披露")
    return result


def fit_and_save(
    cfg: Config, dataset: str, model_name: str, kind: str, X: np.ndarray, meta: pd.DataFrame
) -> Path:
    """在全体数据上重训一个部署用模型并落盘，供 predict 子命令加载。"""
    import joblib

    le = _label_encoder(meta["label"].values)
    model = make_model(model_name, cfg.seed)
    fit_model(model, X, le.transform(meta["label"].values))

    out_dir = cfg.path("runs") / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{kind}_{dataset}_{model_name}.joblib"
    backbone, layers = parse_kind(kind)
    joblib.dump(
        {
            "model": model,
            "labels": list(le.classes_),
            "kind": kind,
            "dataset": dataset,
            "model_name": model_name,
            "backbone": backbone,
            "layers": layers,
            "dim": int(X.shape[1]),
        },
        path,
    )
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="路线 A 基线：手工特征 + SVM/GBDT")
    ap.add_argument("--config", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--dataset", default="both", choices=("fma", "gtzan", "both"))
    ap.add_argument("--model", default="both", choices=("svm", "hgb", "logreg", "mlp", "both"))
    ap.add_argument("--kind", default="handcrafted",
                    help="特征来源：handcrafted（路线 A）或 embed_<backbone>（路线 C）")
    ap.add_argument("--no-save-model", action="store_true",
                    help="不额外训练并保存部署用模型（predict 子命令需要它）")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    manifest = Path(args.manifest).resolve() if args.manifest else (cfg.path("runs") / "manifest.csv")
    if not manifest.exists():
        sys.exit(f"找不到清单 {manifest}，请先运行 build-manifest")

    df = pd.read_csv(manifest)
    prefix = "baseline" if args.kind == "handcrafted" else args.kind
    if args.model == "both":
        models = ("svm", "hgb") if prefix == "baseline" else ("logreg", "mlp")
    else:
        models = (args.model,)

    summary: list[dict] = []
    loaded: dict[str, tuple[np.ndarray, pd.DataFrame]] = {}
    for dataset in (("fma", "gtzan") if args.dataset == "both" else (args.dataset,)):
        part = df[df["dataset"] == ("fma_medium" if dataset == "fma" else "gtzan")]
        X, meta = load_features(cfg, part, kind=args.kind)
        loaded[dataset] = (X, meta)
        print(f"[{prefix}] {dataset}: {X.shape[0]} 个切片，{X.shape[1]} 维，{meta['uid'].nunique()} 首")

        for m in models:
            if dataset == "fma":
                res = run_fma(cfg, m, X, meta, prefix=prefix)
                print(format_report(res, f"FMA medium / {prefix} / {m} / test"))
                summary.append({"dataset": "FMA medium(test)", "model": f"{prefix}+{m}",
                                "accuracy": res["accuracy"], "macro_f1": res["macro_f1"]})
            else:
                res = run_gtzan(cfg, m, X, meta, prefix=prefix)
                print(format_report(res["pooled"], f"GTZAN / {prefix} / {m} / 5 折汇总"))
                summary.append({"dataset": "GTZAN(5折均值)", "model": f"{prefix}+{m}",
                                "accuracy": res["accuracy_mean"], "macro_f1": res["macro_f1_mean"]})

    if summary:
        tbl = pd.DataFrame(summary)
        out = cfg.path("runs") / "reports" / f"{prefix}_summary.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        header = "| 数据集 | 模型 | 准确率 | 宏平均F1 |\n|---|---|---|---|\n"
        body = "".join(
            f"| {r['dataset']} | {r['model']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} |\n"
            for r in summary
        )
        out.write_text(
            f"# 结果汇总（特征来源：{args.kind}）\n\n" + header + body
            + "\n注：GTZAN 无官方划分且未提供艺术家信息，同一艺术家曲目可能跨折，指标偏乐观。\n",
            encoding="utf-8",
        )
        print(f"\n[{prefix}] 汇总写入 {out}")
        print(tbl.to_string(index=False))

    if not args.no_save_model:
        for dataset, (X, meta) in loaded.items():
            for m in models:
                path = fit_and_save(cfg, dataset, m, args.kind, X, meta)
                print(f"[{prefix}] 部署模型已保存: {path}")
    return 0
