"""自建 7 流派测试集的「全类」评测：v1 / v2 两种推理口径 + 混淆矩阵。

与 rock_testset_eval 里旧脚本的差别：
    旧脚本只回答「这首歌是不是 rock」（单类命中）
    本脚本回答「这首歌被判成 7 个流派里的哪一个」（全类命中 + 7×7 混淆矩阵）

数据：D:/Desktop/program/ncmWS/genre_testset/dataset/<genre>/*.mp3
      7 个流派（blues / classical / country / hiphop / jazz / pop / rock）各 100 首。

推理口径与正式推理完全一致：
    v1：前 30 秒 -> 10 个不重叠 3 秒切片 -> 切片概率按曲目平均 -> argmax
    v2：结构分析 -> 高能量 15s/5片(0.45) + 中能量 12s/4片(0.35) + 首段 9s/3片(0.20)
        -> 段内均值 -> 置信度修正 -> 归一化权重 -> 融合
    （v2 走 predict_v2_fast，与 predict_v2 逐项一致，只是把整曲解码与特征做了复用）

产物（不覆盖旧的单类结果与 report.md）：
    selfmade_testset_eval/<genre>_testset_eval/<v1|v2>/
        7class_predictions_long.csv   该流派逐曲 × 7 模型
        7class_per_song.csv           同一张宽表（每首歌一行）
        7class_summary.json           该流派指标 + 该流派在 7 类上的预测分布
        figures/7class_pred_distribution.png
    selfmade_testset_eval/all_genres_testset_eval/<v1|v2>/
        predictions_long.csv          全量逐曲 × 7 模型
        summary.json                  各模型总指标 + 7×7(+其他) 混淆矩阵
        confusion_<model>.csv         每个模型的混淆矩阵
        figures/f01_confusion_grid.png    7 个模型的 7×7 混淆矩阵（行归一化）
        figures/f02_per_genre_recall.png  各流派召回率
        figures/f03_accuracy.png          总准确率 / Top-3 / 宏 F1
        figures/f04_model_scores.png      每个模型的准确率 / 宏精确率 / 宏召回率 / 宏 F1
    selfmade_testset_eval/all_genres_testset_eval/compare/
        summary.json + figures/f01_v1_vs_v2.png   （两种口径都跑过时）

用法（项目根目录、虚拟环境解释器）：
    python selfmade_testset_eval/run_eval_7class.py --protocol both
    python selfmade_testset_eval/run_eval_7class.py --protocol v1 --limit 3      # 每流派前 3 首
    python selfmade_testset_eval/run_eval_7class.py --protocol v2 --workers 2
    python selfmade_testset_eval/run_eval_7class.py --figures-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent                     # selfmade_testset_eval
PROJECT = HERE.parent
ROCK_V1 = HERE / "rock_testset_eval" / "v1"
for p in (str(PROJECT), str(ROCK_V1)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_eval as rock_v1  # noqa: E402  复用模型清单、Featurizer、绘图风格
from src.common.config import load_config  # noqa: E402
from src.ml.predict import predict_scores  # noqa: E402
from src.ml.predict_v2_fast import predict_many  # noqa: E402

DATASET_ROOT = Path(r"D:\Desktop\program\ncmWS\genre_testset\dataset")
GENRES = ["blues", "classical", "country", "hiphop", "jazz", "pop", "rock"]
DISPLAY = {"blues": "Blues", "classical": "Classical", "country": "Country",
           "hiphop": "Hip-Hop", "jazz": "Jazz", "pop": "Pop", "rock": "Rock"}
OTHER = "其他"
COLS = GENRES + [OTHER]
MODELS = rock_v1.MODELS
MODEL_PATHS = [str(PROJECT / "runs" / "models" / m["file"]) for m in MODELS]
TAGS = [m["tag"] for m in MODELS]

PROTOCOL_DESC = {
    "v1": "v1：前 30 秒 -> 10 个不重叠 3 秒切片 -> 切片概率按曲目算术平均 -> argmax",
    "v2": ("v2：结构分析 -> 高能量 15s/5片(0.45) + 中能量 12s/4片(0.35) + 首段 9s/3片(0.20)"
           " -> 段内均值 -> 置信度修正 -> 归一化权重 -> 融合"),
}
V2_ENGINE = "predict_v2_fast（与 predict_v2 逐项一致，复用整曲解码与特征）"


# ---------------------------------------------------------------- 标签口径

def canon(label: str) -> str:
    """模型标签 -> 7 个测试流派之一，对不上就归入「其他」。

    GTZAN 小写（hiphop），FMA 首字母大写且写 Hip-Hop，这里统一。
    """
    s = str(label).strip().lower().replace("hip hop", "hiphop").replace("hip-hop", "hiphop")
    return s if s in GENRES else OTHER


def label_sets() -> dict[str, list[str]]:
    """每个模型能输出的标签集合（用于判断它是否覆盖了 7 个测试流派）。"""
    return {m["tag"]: list(joblib.load(PROJECT / "runs" / "models" / m["file"])["labels"])
            for m in MODELS}


# ---------------------------------------------------------------- 数据与指标

def list_files(genres: list[str], limit: int | None) -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = []
    for g in genres:
        files = sorted((DATASET_ROOT / g).glob("*.mp3"))
        if limit:
            files = files[:limit]
        items.extend((g, f) for f in files)
    return items


def metrics(part: pd.DataFrame, labels_of: dict[str, list[str]], tag: str) -> dict:
    """单个模型在一批曲目上的全类指标 + 混淆矩阵。"""
    n = len(part)
    cm = pd.crosstab(part["genre"], part["pred_canon"]).reindex(
        index=GENRES, columns=COLS, fill_value=0)
    cmv = cm.to_numpy()
    diag = np.diag(cmv[:, : len(GENRES)]).astype(float)
    row = cmv.sum(axis=1).astype(float)
    col = cmv.sum(axis=0)[: len(GENRES)].astype(float)
    recall = np.divide(diag, row, out=np.zeros_like(diag), where=row > 0)
    prec = np.divide(diag, col, out=np.zeros_like(diag), where=col > 0)
    f1 = np.divide(2 * prec * recall, prec + recall, out=np.zeros_like(diag),
                   where=(prec + recall) > 0)

    covered = [g for g in GENRES if canon(g) in {canon(x) for x in labels_of[tag]}]
    idx_cov = [i for i, g in enumerate(GENRES) if g in covered]
    acc = float(part["hit_top1"].mean())

    return {
        "n_songs": n,
        "n_classes": int(part["n_classes"].iloc[0]),
        "class_coverage": covered,
        "top1_acc": round(acc, 4),
        "top3_rate": round(float(part["hit_top3"].mean()), 4),
        "macro_recall_7": round(float(recall.mean()), 4),
        "macro_precision_7": round(float(prec.mean()), 4),
        "macro_f1_7": round(float(f1.mean()), 4),
        "macro_f1_covered": round(float(f1[idx_cov].mean()), 4) if idx_cov else None,
        "random_baseline": round(1 / len(GENRES), 4),
        "lift_vs_random": round(acc / (1 / len(GENRES)), 2),
        "per_genre_recall": {g: round(float(recall[i]), 4) for i, g in enumerate(GENRES)},
        "per_genre_precision": {g: round(float(prec[i]), 4) for i, g in enumerate(GENRES)},
        "per_genre_f1": {g: round(float(f1[i]), 4) for i, g in enumerate(GENRES)},
        "confusion": {
            g: {c: int(cmv[i][j]) for j, c in enumerate(COLS)}
            for i, g in enumerate(GENRES) if row[i] > 0
        },
        "pred_dist": dict(Counter(part["pred_canon"])),
        "mean_slices": round(float(part["n_slices"].mean()), 2),
        "mean_sec_score": (round(float(part["sec_score"].mean()), 4)
                           if part["sec_score"].notna().any() else None),
    }


# ---------------------------------------------------------------- 推理：v1

def evaluate_v1(items: list[tuple[str, Path]], cfg) -> tuple[list[dict], list[dict], dict]:
    bundles = {m["tag"]: joblib.load(PROJECT / "runs" / "models" / m["file"]) for m in MODELS}
    for m in MODELS:
        b = bundles[m["tag"]]
        print(f"[模型] {m['tag']:<18s} 类别={len(b['labels'])} dim={b['dim']}", flush=True)

    feat = rock_v1.Featurizer(cfg)
    # 预热：注意目标歌曲可能全部解码失败，这里用第一首能读的
    for kind in dict.fromkeys(m["kind"] for m in MODELS):
        for _, path in items:
            if feat.get(kind, path) is not None:
                break
    feat.total_sec.clear()
    feat.reset()

    rows: list[dict] = []
    fails: list[dict] = []
    t_all = time.perf_counter()
    for i, (genre, path) in enumerate(items, 1):
        feat.reset()
        t_song = time.perf_counter()
        song_rows: list[dict] = []
        try:
            for m in MODELS:
                bundle = bundles[m["tag"]]
                X = feat.get(m["kind"], path)
                if X is None or X.shape[0] == 0:
                    raise RuntimeError("无法解码或音频过短")
                if X.shape[1] != bundle["dim"]:
                    raise RuntimeError(f"维度不匹配：期望 {bundle['dim']}，实际 {X.shape[1]}")
                t0 = time.perf_counter()
                scores = predict_scores(bundle, X)
                sec = time.perf_counter() - t0
                labels = list(bundle["labels"])
                order = np.argsort(scores)[::-1]
                top1 = str(labels[order[0]])
                top3 = [str(labels[j]) for j in order[:3]]
                song_rows.append({
                    "file": path.name, "genre": genre, "model": m["tag"],
                    "family": m["family"], "kind": m["kind"],
                    "n_classes": len(labels), "n_slices": int(X.shape[0]),
                    "top1": top1, "pred_canon": canon(top1),
                    "p_top1": float(scores[order[0]]),
                    "top3": " / ".join(top3),
                    "hit_top1": canon(top1) == genre,
                    "hit_top3": any(canon(x) == genre for x in top3),
                    "sec_score": round(sec, 4),
                    "sec_struct": 0.0,
                    "fallback": False, "n_segments": None, "agreement": None,
                })
        except Exception as exc:  # 单曲失败不影响整体
            fails.append({"file": path.name, "genre": genre,
                          "error": f"{type(exc).__name__}: {exc}"})
            print(f"[失败] {path.name}: {fails[-1]['error']}", flush=True)

        sec_song = time.perf_counter() - t_song
        for r in song_rows:
            r["sec_song"] = round(sec_song, 3)
        rows.extend(song_rows)
        if i % 20 == 0 or i == len(items):
            print(f"[v1 进度] {i}/{len(items)}  {time.perf_counter() - t_all:.0f}s", flush=True)

    timing = {
        "total_sec": round(time.perf_counter() - t_all, 1),
        "song_sec_mean": round(float(np.mean([r["sec_song"] for r in rows])) if rows else 0, 3),
        "feat_sec_per_kind": {k: round(v / max(1, len(items)), 3)
                              for k, v in feat.total_sec.items()},
    }
    return rows, fails, timing


# ---------------------------------------------------------------- 推理：v2

def evaluate_v2(items: list[tuple[str, Path]], workers: int) -> tuple[list[dict], list[dict], dict]:
    files = [p for _, p in items]
    genre_of = {str(p): g for g, p in items}
    t_all = time.perf_counter()
    out = predict_many(None, MODEL_PATHS, files, workers=workers, topk=5)
    sec_all = time.perf_counter() - t_all

    rows: list[dict] = []
    fails: list[dict] = []
    for path, res, err in out:
        genre = genre_of[path]
        if err or not res:
            fails.append({"file": Path(path).name, "genre": genre, "error": err or "空结果"})
            print(f"[失败] {Path(path).name}: {err}", flush=True)
            continue
        for m, r in zip(MODELS, res):
            labels = list(r["labels"])
            scores = np.asarray(r["scores"])
            top1 = str(labels[r["order"][0]])
            top3 = [str(labels[j]) for j in r["order"][:3]]
            rows.append({
                "file": Path(path).name, "genre": genre, "model": m["tag"],
                "family": m["family"], "kind": m["kind"],
                "n_classes": len(labels), "n_slices": int(r["n_slices"]),
                "top1": top1, "pred_canon": canon(top1),
                "p_top1": float(scores[r["order"][0]]),
                "top3": " / ".join(top3),
                "hit_top1": canon(top1) == genre,
                "hit_top3": any(canon(x) == genre for x in top3),
                "sec_score": float("nan"),
                "sec_struct": float(r["timings"].get("structure", 0.0)),
                "sec_song": float(r["elapsed"]),
                "fallback": bool(r["fallback"]), "n_segments": r["n_segments"],
                "agreement": float(r["agreement"]),
            })

    per_song = pd.DataFrame(rows).drop_duplicates("file") if rows else pd.DataFrame()
    timing = {
        "total_sec": round(sec_all, 1),
        "song_sec_mean": round(float(per_song["sec_song"].mean()), 3) if len(per_song) else 0.0,
        "struct_sec_mean": round(float(per_song["sec_struct"].mean()), 3) if len(per_song) else 0.0,
        "workers": workers,
    }
    return rows, fails, timing


# ---------------------------------------------------------------- 输出

def _wide(long: pd.DataFrame) -> pd.DataFrame:
    keys = ["file", "genre"]
    top1 = long.pivot_table(index=keys, columns="model", values="top1",
                            aggfunc="first").reset_index()
    hit = long.pivot_table(index=keys, columns="model", values="hit_top1",
                           aggfunc="first").reset_index()
    hit.columns = [c if c in keys else f"hit[{c}]" for c in hit.columns]
    return top1.merge(hit, on=keys, how="left")


def plot_pred_dist(part: pd.DataFrame, out: Path, title: str) -> None:
    plt = rock_v1._style()
    palette = plt.get_cmap("tab10").colors
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    left = np.zeros(len(TAGS))
    for gi, g in enumerate(COLS):
        vals = np.array([int((part[(part["model"] == t)]["pred_canon"] == g).sum())
                         for t in TAGS], float)
        if vals.sum() == 0:
            continue
        ax.barh(np.arange(len(TAGS)), vals, left=left,
                label=DISPLAY.get(g, g),
                color=palette[gi % 10] if g != OTHER else "#BBBBBB",
                edgecolor="white", linewidth=0.6)
        left += vals
    ax.set_yticks(np.arange(len(TAGS)))
    ax.set_yticklabels(TAGS)
    ax.invert_yaxis()
    ax.set_xlabel(f"曲目数（共 {int(left.max())} 首）")
    ax.set_title(title)
    ax.legend(ncol=min(8, len(COLS)), fontsize=8, loc="lower center",
              bbox_to_anchor=(0.5, -0.3), framealpha=0.9)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def write_protocol(protocol: str, rows: list[dict], fails: list[dict], timing: dict,
                   labels_of: dict[str, list[str]]) -> dict:
    long = pd.DataFrame(rows)
    if long.empty:
        raise SystemExit("没有任何成功结果，无法写产物")

    # 逐流派
    for g in GENRES:
        part = long[long["genre"] == g]
        if part.empty:
            continue
        out = HERE / f"{g}_testset_eval" / protocol
        out.mkdir(parents=True, exist_ok=True)
        part.to_csv(out / "7class_predictions_long.csv", index=False, encoding="utf-8-sig")
        _wide(part).to_csv(out / "7class_per_song.csv", index=False, encoding="utf-8-sig")

        summary = {
            "dataset": {"genre": g, "root": str(DATASET_ROOT / g),
                        "n_songs": int(part["file"].nunique()), "n_models": len(MODELS)},
            "protocol": PROTOCOL_DESC[protocol],
            "engine": V2_ENGINE if protocol == "v2" else "src.ml.predict（v1 原始实现）",
            "models": {t: metrics(part[part["model"] == t], labels_of, t) for t in TAGS},
            "timing": timing,
            "global_report": str(HERE / "all_genres_testset_eval" / protocol / "summary.json"),
            "note": ("本文件是该流派（真实类别）在全类口径下的明细；"
                     "完整 7×7 混淆矩阵见 global_report。"),
        }
        (out / "7class_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        plot_pred_dist(part, out / "figures" / "7class_pred_distribution.png",
                       f"{DISPLAY[g]}（{part['file'].nunique()} 首）：各模型 Top-1 判到哪一类")

    # 全局
    gout = HERE / "all_genres_testset_eval" / protocol
    gout.mkdir(parents=True, exist_ok=True)
    long.to_csv(gout / "predictions_long.csv", index=False, encoding="utf-8-sig")
    _wide(long).to_csv(gout / "per_song.csv", index=False, encoding="utf-8-sig")

    # 注意：Chuck Berry - Johnny B. Goode 同时出现在 blues 与 rock 两个目录，
    # 因此去重必须带上 genre，否则会把 700 首错算成 699 首。
    per_song = long.drop_duplicates(["file", "genre"])
    summary = {
        "dataset": {
            "root": str(DATASET_ROOT), "genres": GENRES,
            "counts": {g: int((per_song["genre"] == g).sum()) for g in GENRES},
            "n_songs": int(len(per_song)),
            "n_models": len(MODELS),
        },
        "protocol": PROTOCOL_DESC[protocol],
        "engine": V2_ENGINE if protocol == "v2" else "src.ml.predict（v1 原始实现）",
        "label_mapping": {
            "目标类别": GENRES,
            "规则": "模型标签小写并把 hip hop / hip-hop 归一为 hiphop；不在 7 类内的一律记作「其他」",
        },
        "models": {t: metrics(long[long["model"] == t], labels_of, t) for t in TAGS},
        "failures": fails,
        "timing": timing,
    }
    (gout / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    for t in TAGS:
        cm = long[long["model"] == t]
        mat = pd.crosstab(cm["genre"], cm["pred_canon"]).reindex(
            index=GENRES, columns=COLS, fill_value=0)
        mat.to_csv(gout / f"confusion_{t.replace(' · ', '_').replace(' ', '')}.csv",
                   encoding="utf-8-sig")
    return summary


# ---------------------------------------------------------------- 作图

# 同一大类（GTZAN / FMA）用同色系的不同色号，组内由深到浅。
FAMILY_SHADES = {
    "GTZAN": ["#123B5E", "#2E5C8A", "#7BA7C7"],                    # 蓝
    "FMA": ["#6E1B18", "#B03A36", "#D98577", "#EFC3B8"],           # 红
}


def model_palette() -> dict[str, str]:
    """模型 -> 颜色：同族同色系，族内不同色号，保证图例可区分。"""
    pal: dict[str, str] = {}
    for fam, shades in FAMILY_SHADES.items():
        members = [m["tag"] for m in MODELS if m["family"] == fam]
        for tag, color in zip(members, shades):
            pal[tag] = color
    return pal


def make_figures(protocol: str) -> None:
    plt = rock_v1._style()
    gout = HERE / "all_genres_testset_eval" / protocol
    s = json.loads((gout / "summary.json").read_text(encoding="utf-8"))
    fig_dir = gout / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    models = TAGS
    palette = model_palette()

    # f01 7 个模型的混淆矩阵（行归一化）
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.6))
    for ax, m in zip(axes.ravel(), models):
        cm = s["models"][m]["confusion"]
        labels = list(cm)
        mat = np.array([[cm[t][c] for c in COLS] for t in labels], float)
        norm = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1) * 100
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(np.arange(len(COLS)))
        ax.set_xticklabels([DISPLAY.get(c, c) for c in COLS], rotation=55, ha="right", fontsize=7)
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels([DISPLAY.get(c, c) for c in labels], fontsize=7)
        for i in range(len(labels)):
            for j in range(len(COLS)):
                v = mat[i][j]
                if v:
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                            color="white" if norm[i][j] > 55 else "#333")
        ax.set_title(f"{m}\nTop-1 {s['models'][m]['top1_acc'] * 100:.1f}% · "
                     f"宏F1 {s['models'][m]['macro_f1_7'] * 100:.1f}%", fontsize=9)
    for ax in axes.ravel()[len(models):]:
        ax.axis("off")
    fig.suptitle(f"7 个模型的混淆矩阵（{protocol}，行归一化 %；行为真实流派，列为预测流派）",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "f01_confusion_grid.png", dpi=150)
    plt.close(fig)

    # f02 各流派召回率
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(13.0, 5.9))
    x = np.arange(len(GENRES))
    w = 0.82 / len(models)
    for k, m in enumerate(models):
        vals = [s["models"][m]["per_genre_recall"][g] * 100 for g in GENRES]
        ax.bar(x + (k - (len(models) - 1) / 2) * w, vals, w,
               color=palette[m], edgecolor="white", linewidth=0.5)
    ax.axhline(100 / 7, ls="--", lw=1, color="#888", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[g] for g in GENRES])
    ax.set_ylabel("召回率 (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"各流派召回率（{protocol}，700 首）：同一流派被多少模型判对",
                 fontsize=11)
    handles = [Patch(facecolor=palette[m], edgecolor="white", label=m) for m in models]
    handles.append(Line2D([0], [0], color="#888", ls="--", lw=1, label="随机基线 14.3%"))
    ax.legend(handles=handles, ncol=8, fontsize=7.2, loc="upper center",
              bbox_to_anchor=(0.5, -0.085), frameon=False,
              handlelength=1.4, columnspacing=0.9, handletextpad=0.4)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "f02_per_genre_recall.png", dpi=160)
    plt.close(fig)

    # f03 总准确率 / Top-3 / 宏 F1
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    x = np.arange(len(models))
    w = 0.27
    acc = [s["models"][m]["top1_acc"] * 100 for m in models]
    top3 = [s["models"][m]["top3_rate"] * 100 for m in models]
    mf1 = [s["models"][m]["macro_f1_7"] * 100 for m in models]
    ax.bar(x - w, acc, w, label="Top-1 准确率", color="#2E5C8A")
    ax.bar(x, top3, w, label="Top-3 命中", color="#8FB4D9")
    ax.bar(x + w, mf1, w, label="宏 F1（7 类）", color="#C0504D")
    for xi, v in zip(x, acc):
        ax.text(xi - w, v + 1.2, f"{v:.0f}", ha="center", fontsize=8.5)
    ax.axhline(100 / 7, ls="--", lw=1, color="#777", label="随机基线 14.3%")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=16, ha="right")
    ax.set_ylabel("百分比 (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"7 类全测：各模型整体表现（{protocol}，700 首）")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "f03_accuracy.png", dpi=160)
    plt.close(fig)

    # f04 每个模型的四项整体得分：准确率 / 宏精确率 / 宏召回率 / 宏 F1
    fig, ax = plt.subplots(figsize=(12.3, 5.4))
    x = np.arange(len(models))
    w = 0.2
    series = [
        ("准确率（Top-1）", "top1_acc", "#123B5E"),
        ("宏精确率（7 类）", "macro_precision_7", "#2E5C8A"),
        ("宏召回率（7 类）", "macro_recall_7", "#7BA7C7"),
        ("宏 F1（7 类）", "macro_f1_7", "#B03A36"),
    ]
    for k, (name, key, color) in enumerate(series):
        vals = [s["models"][m][key] * 100 for m in models]
        bars = ax.bar(x + (k - 1.5) * w, vals, w, label=name, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.4, rotation=90,
                    color="#333")
    ax.axhline(100 / 7, ls="--", lw=1, color="#777", label="随机基线 14.3%")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=16, ha="right")
    ax.set_ylabel("百分比 (%)")
    ax.set_ylim(0, 78)
    ax.set_title(f"各模型四项整体得分（{protocol}，700 首）")
    ax.legend(fontsize=8.5, loc="upper right", ncol=2)
    ax.grid(axis="y", alpha=0.25)
    # 单标签任务下，宏召回率在数学上恒等于准确率，图里两柱等高不是画错。
    fig.text(0.01, 0.005,
             "注：曲目只属于一个流派且 7 类各 100 首，故宏召回率与准确率恒等（两柱等高）；"
             "精确率/F1 为 7 类宏平均，模型未覆盖的类别按 0 计入。",
             fontsize=7.5, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(fig_dir / "f04_model_scores.png", dpi=160)
    plt.close(fig)
    print(f"[图] {protocol} 已生成 4 张 -> {fig_dir}", flush=True)


def make_compare() -> dict | None:
    a = HERE / "all_genres_testset_eval" / "v1" / "summary.json"
    b = HERE / "all_genres_testset_eval" / "v2" / "summary.json"
    if not (a.exists() and b.exists()):
        return None
    s1 = json.loads(a.read_text(encoding="utf-8"))
    s2 = json.loads(b.read_text(encoding="utf-8"))
    out = {}
    for m in TAGS:
        x, y = s1["models"][m], s2["models"][m]
        out[m] = {
            "family": x["n_classes"],
            "acc_v1": x["top1_acc"], "acc_v2": y["top1_acc"],
            "delta_acc_pt": round((y["top1_acc"] - x["top1_acc"]) * 100, 1),
            "top3_v1": x["top3_rate"], "top3_v2": y["top3_rate"],
            "delta_top3_pt": round((y["top3_rate"] - x["top3_rate"]) * 100, 1),
            "mf1_v1": x["macro_f1_7"], "mf1_v2": y["macro_f1_7"],
            "delta_mf1_pt": round((y["macro_f1_7"] - x["macro_f1_7"]) * 100, 1),
            "recall_delta_pt": {g: round((y["per_genre_recall"][g] - x["per_genre_recall"][g]) * 100, 1)
                                for g in GENRES},
        }
    cmp_dir = HERE / "all_genres_testset_eval" / "compare"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    payload = {"v1_protocol": s1["protocol"], "v2_protocol": s2["protocol"],
               "v1_timing": s1["timing"], "v2_timing": s2["timing"], "models": out}
    (cmp_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                          encoding="utf-8")

    plt = rock_v1._style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    x = np.arange(len(TAGS))
    w = 0.36
    acc1 = [out[m]["acc_v1"] * 100 for m in TAGS]
    acc2 = [out[m]["acc_v2"] * 100 for m in TAGS]
    axes[0].bar(x - w / 2, acc1, w, label="v1", color="#8C8C8C")
    axes[0].bar(x + w / 2, acc2, w, label="v2", color="#2E5C8A")
    for xi, v1, v2v, m in zip(x, acc1, acc2, TAGS):
        d = out[m]["delta_acc_pt"]
        axes[0].text(xi, max(v1, v2v) + 3.5, f"{d:+.1f}", ha="center", fontsize=8,
                     color="#1F7A1F" if d > 0 else ("#B22222" if d < 0 else "#777"))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(TAGS, rotation=16, ha="right", fontsize=8)
    axes[0].set_ylabel("Top-1 准确率 (%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("整体准确率：v1 vs v2")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    xg = np.arange(len(GENRES))
    best = max(TAGS, key=lambda m: out[m]["acc_v2"])
    d = [out[best]["recall_delta_pt"][g] for g in GENRES]
    axes[1].bar(xg, d, 0.55, color=["#2E8B57" if v > 0 else "#C0504D" for v in d])
    axes[1].axhline(0, color="#333", lw=0.8)
    for xi, v in zip(xg, d):
        axes[1].text(xi, v + (0.5 if v >= 0 else -1.5), f"{v:+.1f}", ha="center", fontsize=8)
    axes[1].set_xticks(xg)
    axes[1].set_xticklabels([DISPLAY[g] for g in GENRES], rotation=16, ha="right")
    axes[1].set_ylabel("召回率变化 (pt)")
    axes[1].set_title(f"各流派召回率变化（{best}）")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    (cmp_dir / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(cmp_dir / "figures" / "f01_v1_vs_v2.png", dpi=160)
    plt.close(fig)
    print(f"[图] v1 vs v2 对比 -> {cmp_dir}", flush=True)
    return payload


# ---------------------------------------------------------------- CLI

def _print_table(summary: dict) -> None:
    print(f"\n{'模型':<18s}{'Top-1':>7s}{'Top-3':>7s}{'宏F1':>7s}   "
          f"{'  '.join(DISPLAY[g][:5] for g in GENRES)}")
    for t in TAGS:
        s = summary["models"][t]
        rec = "  ".join(f"{s['per_genre_recall'][g] * 100:5.1f}" for g in GENRES)
        print(f"{t:<18s}{s['top1_acc'] * 100:6.1f}%{s['top3_rate'] * 100:6.1f}%"
              f"{s['macro_f1_7'] * 100:6.1f}%   {rec}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="自建测试集 7 类全测（v1 / v2）+ 混淆矩阵")
    ap.add_argument("--protocol", choices=["v1", "v2", "both"], default="both")
    ap.add_argument("--genres", default=None, help="逗号分隔，默认全部 7 个流派")
    ap.add_argument("--limit", type=int, default=None, help="每个流派只取前 N 首（调试）")
    ap.add_argument("--workers", type=int, default=2, help="v2 的多进程数")
    ap.add_argument("--figures-only", action="store_true", help="只重画图（需已有 summary.json）")
    args = ap.parse_args(argv)

    genres = [g.strip() for g in args.genres.split(",")] if args.genres else GENRES
    bad = [g for g in genres if g not in GENRES]
    if bad:
        raise SystemExit(f"未知流派：{bad}，可选 {GENRES}")

    cfg = load_config()
    labels_of = {m["tag"]: list(joblib.load(PROJECT / "runs" / "models" / m["file"])["labels"])
                 for m in MODELS}

    if not args.figures_only:
        items = list_files(genres, args.limit)
        missing = [g for g in genres if not (DATASET_ROOT / g).is_dir()]
        if missing:
            raise SystemExit(f"找不到流派目录：{missing}")
        print(f"[数据] {len(items)} 首，流派 {genres}"
              + (f"（每流派前 {args.limit} 首）" if args.limit else ""), flush=True)

        protos = ["v1", "v2"] if args.protocol == "both" else [args.protocol]
        for proto in protos:
            print(f"\n===== {proto} =====", flush=True)
            if proto == "v1":
                rows, fails, timing = evaluate_v1(items, cfg)
            else:
                rows, fails, timing = evaluate_v2(items, args.workers)
            summary = write_protocol(proto, rows, fails, timing, labels_of)
            _print_table(summary)

    for proto in (["v1", "v2"] if args.protocol == "both" else [args.protocol]):
        if (HERE / "all_genres_testset_eval" / proto / "summary.json").exists():
            make_figures(proto)
    make_compare()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
