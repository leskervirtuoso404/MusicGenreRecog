"""切片级预测 -> 曲目级预测的聚合，以及统一的评估与报告输出。

两个基准（FMA 官方划分、GTZAN 分层 5 折）与两条路线（A 传统基线、C 预训练 embedding）
都复用这里，保证指标口径一致。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def aggregate_by_track(scores: np.ndarray, uids: list[str]) -> tuple[list[str], np.ndarray]:
    """把切片级得分按曲目求平均。返回 (曲目 id 列表, (n_track, n_class) 得分)。"""
    codes, order = pd.factorize(pd.Series(uids), sort=False)
    acc = np.zeros((len(order), scores.shape[1]), dtype=np.float64)
    np.add.at(acc, codes, scores)
    counts = np.bincount(codes, minlength=len(order)).reshape(-1, 1)
    return list(order), acc / np.maximum(counts, 1)


def softmax(x: np.ndarray) -> np.ndarray:
    """把 decision_function 之类的实值得分压成概率；只用于聚合，不用于判定。"""
    z = x - x.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    labels: list[str],
    top_k: int = 3,
) -> dict:
    """返回准确率、宏平均 F1、逐类指标与 Top-k 命中率。"""
    from sklearn.metrics import accuracy_score, classification_report, f1_score, top_k_accuracy_score

    label_to_idx = {c: i for i, c in enumerate(labels)}
    y_idx = np.array([label_to_idx[v] for v in y_true])

    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    out = {
        "n_tracks": int(len(y_true)),
        "n_classes": len(labels),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class": {
            c: {
                "precision": float(report[c]["precision"]),
                "recall": float(report[c]["recall"]),
                "f1": float(report[c]["f1-score"]),
                "support": int(report[c]["support"]),
            }
            for c in labels
            if c in report
        },
    }
    if scores is not None:
        k = min(top_k, len(labels))
        try:
            out[f"top{k}_accuracy"] = float(
                top_k_accuracy_score(y_idx, scores, k=k, labels=list(range(len(labels))))
            )
        except Exception:
            pass
    return out


def save_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    out_png: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sklearn.metrics import confusion_matrix

    # 图里的标题与坐标轴是中文，DejaVu Sans 没有这些字形，找一个系统 CJK 字体
    installed = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    for font in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"):
        if font in installed:
            plt.rcParams["font.sans-serif"] = [font]
            plt.rcParams["axes.unicode_minus"] = False
            break

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.8) + 2, max(5, len(labels) * 0.7) + 1))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="按真实类归一化")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def save_json(obj: dict, out_json: Path, extra_note: str | None = None) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(obj)
    if extra_note:
        payload["_note"] = extra_note
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def format_report(result: dict, title: str) -> str:
    lines = [
        f"== {title} ==",
        f"曲目数 {result['n_tracks']}  类别数 {result['n_classes']}",
        f"准确率   {result['accuracy']:.4f}",
        f"宏平均F1 {result['macro_f1']:.4f}",
    ]
    for key in sorted(k for k in result if k.startswith("top") and k.endswith("_accuracy")):
        lines.append(f"{key:9s}{result[key]:.4f}")
    lines.append("逐类 F1 / 召回 / 支持数:")
    for c, m in result["per_class"].items():
        lines.append(f"  {c:12s} F1={m['f1']:.3f}  R={m['recall']:.3f}  n={m['support']}")
    return "\n".join(lines)
