"""在自建 rock 测试集上评测 GTZAN 与 FMA 两条训练来源的模型。

数据：D:/Desktop/program/ncmWS/genre_testset/dataset/rock/*.mp3（100 首，全部为摇滚）
推理口径与训练/线上完全一致（v1）：取前 30 秒 -> 10 个 3 秒切片 -> 切片概率按曲目平均。
由于测试集单类，指标定义为「Top-1 判为 rock 的比例」，并附 Top-3 命中率、P(rock)、
Top-1 置信度与误判去向。

用法（在项目根目录、使用虚拟环境解释器）：
    python selfmade_testset_eval/rock_testset_eval/v1/run_eval.py
    python selfmade_testset_eval/rock_testset_eval/v1/run_eval.py --figures-only
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "ml").is_dir())
OUT = Path(__file__).resolve().parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.common.audio import load  # noqa: E402
from src.common.config import load_config  # noqa: E402
from src.common.features import segment_features  # noqa: E402
from src.ml.predict import predict_scores  # noqa: E402

MP3_DIR = Path(r"D:\Desktop\program\ncmWS\genre_testset\dataset\rock")
CSV_PATH = Path(r"D:\Desktop\program\ncmWS\genre_testset\data\testset_rock.csv")
TARGET = "rock"

# 7 个已训练模型：3 个 GTZAN 来源 + 4 个 FMA 来源
MODELS = [
    {"tag": "GTZAN · MERT-L12", "family": "GTZAN", "kind": "embed_mert95",
     "file": "embed_mert95_gtzan_logreg.joblib", "note": "10 类 / 末层 768 维 / LogReg"},
    {"tag": "GTZAN · 手工-SVM", "family": "GTZAN", "kind": "handcrafted",
     "file": "handcrafted_gtzan_svm.joblib", "note": "10 类 / 102 维 / SVC-rbf"},
    {"tag": "GTZAN · 手工-HGB", "family": "GTZAN", "kind": "handcrafted",
     "file": "handcrafted_gtzan_hgb.joblib", "note": "10 类 / 102 维 / HistGBDT"},
    {"tag": "FMA · MERT-L6-12", "family": "FMA", "kind": "embed_mert95_L6-12",
     "file": "embed_mert95_L6-12_fma_logreg.joblib", "note": "16 类 / L6-12 拼接 5376 维 / LogReg"},
    {"tag": "FMA · MERT-L12", "family": "FMA", "kind": "embed_mert95",
     "file": "embed_mert95_fma_logreg.joblib", "note": "16 类 / 末层 768 维 / LogReg"},
    {"tag": "FMA · 手工-SVM", "family": "FMA", "kind": "handcrafted",
     "file": "handcrafted_fma_svm.joblib", "note": "8 类 / 102 维 / SVC-rbf"},
    {"tag": "FMA · 手工-HGB", "family": "FMA", "kind": "handcrafted",
     "file": "handcrafted_fma_hgb.joblib", "note": "8 类 / 102 维 / HistGBDT"},
]


# ---------------------------------------------------------------- 元数据匹配
def _norm(text: str) -> str:
    """去掉空格、标点与大小写差异，便于文件名与 CSV 歌名对齐。"""
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(text).lower())


def load_metadata() -> tuple[pd.DataFrame, dict[str, list[dict]]]:
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    df = df.rename(columns={
        "歌曲名称": "title", "歌手": "artist", "总时长": "duration",
        "语种": "language", "数据来源": "source", "歌单位置": "rank",
    })
    index: dict[str, list[dict]] = {}
    for rec in df.to_dict("records"):
        index.setdefault(_norm(rec["title"]), []).append(rec)
    return df, index


def match_meta(stem: str, index: dict[str, list[dict]]) -> dict:
    """文件名形如 "Queen - Bohemian Rhapsody"，按歌名匹配，必要时用歌手消歧。"""
    parts = stem.split(" - ", 1)
    artist, title = (parts[0], parts[1]) if len(parts) == 2 else ("", stem)
    cands = index.get(_norm(title), [])
    if len(cands) > 1:
        same = [c for c in cands if _norm(c["artist"]) == _norm(artist.replace("_", ""))]
        cands = same or cands
    if cands:
        rec = cands[0]
        return {
            "title": rec["title"], "artist": rec["artist"], "language": rec["language"],
            "source": rec["source"], "rank": rec["rank"], "meta_matched": True,
        }
    return {
        "title": title, "artist": artist.replace("_", "/"), "language": "",
        "source": "", "rank": None, "meta_matched": False,
    }


# ---------------------------------------------------------------- 特征提取
class Featurizer:
    """按 kind 惰性提特征，同一首歌每种 kind 只算一次。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.cache: dict[str, np.ndarray | None] = {}
        self._embedders: dict[str, object] = {}
        self.sec: dict[str, float] = {}
        self.total_sec: dict[str, float] = {}

    def _embedder(self, layers: str):
        if layers not in self._embedders:
            from src.ml.embedding import Embedder

            t0 = time.perf_counter()
            self._embedders[layers] = Embedder("mert95", layers=layers)
            print(f"[embedder] layers={layers} device={self._embedders[layers].device} "
                  f"dim={self._embedders[layers].dim} 加载 {time.perf_counter() - t0:.1f}s", flush=True)
        return self._embedders[layers]

    def reset(self) -> None:
        """每首歌开始前清空，避免把上一首的特征带过来。"""
        self.cache.clear()
        self.sec.clear()

    def get(self, kind: str, path: Path) -> np.ndarray | None:
        if kind in self.cache:
            return self.cache[kind]
        t0 = time.perf_counter()
        if kind == "handcrafted":
            y = load(path, sr=self.cfg["audio.sample_rate"],
                     max_seconds=self.cfg["audio.clip_seconds"])
            X = None if y is None else segment_features(y, self.cfg["audio.sample_rate"], self.cfg)
        elif kind == "embed_mert95":
            X = self._embedder("last").embed_file(
                path, max_seconds=self.cfg["audio.clip_seconds"],
                seg_seconds=self.cfg["audio.segment_seconds"])
        else:  # embed_mert95_L6-12
            X = self._embedder("6-12").embed_file(
                path, max_seconds=self.cfg["audio.clip_seconds"],
                seg_seconds=self.cfg["audio.segment_seconds"])
        self.sec[kind] = time.perf_counter() - t0
        self.total_sec[kind] = self.total_sec.get(kind, 0.0) + self.sec[kind]
        self.cache[kind] = X
        return X


# ---------------------------------------------------------------- 指标
def canon(label: str) -> str:
    """统一两个数据集的标签写法（rock / Rock、hiphop / Hip-Hop）。"""
    s = label.lower().replace("hip-hop", "hiphop")
    if s == "hiphop":
        return "Hip-Hop"
    if s == "soul-rnb":
        return "Soul-RnB"
    return s.title()


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarize(long: pd.DataFrame) -> dict:
    """按模型汇总指标。"""
    out = {}
    for tag, part in long.groupby("model", sort=False):
        n = len(part)
        hit1 = int(part["hit_top1"].sum())
        hit3 = int(part["hit_top3"].sum())
        lo, hi = wilson_ci(hit1, n)
        dist = Counter(canon(c) for c in part["top1"])
        n_cls = int(part["n_classes"].iloc[0])
        out[tag] = {
            "family": part["family"].iloc[0],
            "feature": part["kind"].iloc[0],
            "n_songs": n,
            "n_classes": n_cls,
            "top1_rock": hit1,
            "top1_acc": round(hit1 / n, 4),
            "top1_ci95": [round(lo, 4), round(hi, 4)],
            "top3_rock": hit3,
            "top3_rate": round(hit3 / n, 4),
            "p_rock_mean": round(float(part["p_rock"].mean()), 4),
            "p_rock_median": round(float(part["p_rock"].median()), 4),
            "conf_top1_mean": round(float(part["p_top1"].mean()), 4),
            "random_baseline": round(1.0 / n_cls, 4),
            "lift_vs_random": round((hit1 / n) / (1.0 / n_cls), 2),
            "pred_top1_dist": dict(dist.most_common()),
            "mean_slices": round(float(part["n_slices"].mean()), 2),
            "mean_sec_score": round(float(part["sec_score"].mean()), 4),
        }
    return out


def subgroup(long: pd.DataFrame, col: str) -> list[dict]:
    rows = []
    for (tag, key), part in long.groupby(["model", col], sort=False):
        if not isinstance(key, str) or not key:
            continue
        rows.append({"model": tag, "group": key, "n": len(part),
                     "acc": round(float(part["hit_top1"].mean()), 4)})
    return rows


# ---------------------------------------------------------------- 主流程
def evaluate(limit: int | None = None) -> dict:
    cfg = load_config()
    _, index = load_metadata()
    files = sorted(MP3_DIR.glob("*.mp3"))
    if limit:
        files = files[:limit]
    print(f"[数据] {len(files)} 个 mp3，目标类别 = {TARGET}", flush=True)

    bundles = {}
    for m in MODELS:
        path = PROJECT / "runs" / "models" / m["file"]
        bundles[m["tag"]] = joblib.load(path)
        print(f"[模型] {m['tag']:<18s} 类别={len(bundles[m['tag']]['labels'])} "
              f"dim={bundles[m['tag']]['dim']}", flush=True)

    feat = Featurizer(cfg)
    rows: list[dict] = []
    raw_dir = OUT / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 预热：提前加载 embedding 权重，避免把模型加载时间算进第一首的耗时
    t_warm = time.perf_counter()
    for kind in dict.fromkeys(m["kind"] for m in MODELS):
        feat.get(kind, files[0])
    feat.reset()
    feat.total_sec.clear()
    print(f"[预热] 特征提取器就绪 {time.perf_counter() - t_warm:.1f}s（不计入单首计时）", flush=True)

    t_all = time.perf_counter()
    for i, path in enumerate(files, 1):
        meta = match_meta(path.stem, index)
        record = {"file": path.name, **meta, "models": {}}
        feat.reset()
        song_rows: list[dict] = []
        t_song = time.perf_counter()
        try:
            for m in MODELS:
                tag = m["tag"]
                bundle = bundles[tag]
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
                top1 = labels[order[0]]
                top3 = [labels[j] for j in order[:3]]
                # GTZAN 标签小写（rock），FMA 标签首字母大写（Rock），统一按小写比对
                tgt_idx = next((j for j, lab in enumerate(labels) if lab.lower() == TARGET), None)
                p_rock = float(scores[tgt_idx]) if tgt_idx is not None else 0.0
                record["models"][tag] = {
                    "top1": top1, "top3": top3, "p_top1": float(scores[order[0]]),
                    "p_rock": p_rock, "n_slices": int(X.shape[0]),
                    "scores": {labels[j]: float(scores[j]) for j in order},
                }
                song_rows.append({
                    "file": path.name, "title": meta["title"], "artist": meta["artist"],
                    "language": meta["language"], "source": meta["source"],
                    "meta_matched": meta["meta_matched"],
                    "model": tag, "family": m["family"], "kind": m["kind"],
                    "n_classes": len(labels), "n_slices": int(X.shape[0]),
                    "top1": top1, "p_top1": float(scores[order[0]]), "p_rock": p_rock,
                    "top3": " / ".join(top3),
                    "hit_top1": top1.lower() == TARGET,
                    "hit_top3": any(lab.lower() == TARGET for lab in top3),
                    "sec_score": sec,
                })
        except Exception as exc:  # 单曲失败不影响整体
            record["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[失败] {path.name}: {record['error']}", flush=True)
        # 计时：sec_song = 该首 3 种特征提取（含解码）+ 7 个模型打分
        sec_song = time.perf_counter() - t_song
        feat_song = sum(feat.sec.values())
        for r in song_rows:
            r["sec_song"] = round(sec_song, 3)
            r["sec_feat"] = round(feat_song, 3)
        rows.extend(song_rows)
        record["timing"] = {"sec_song": round(sec_song, 3),
                            "sec_feat": round(feat_song, 3),
                            "by_kind": {k: round(v, 3) for k, v in feat.sec.items()}}
        (raw_dir / f"{path.stem}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        if i % 10 == 0 or i == len(files):
            print(f"[进度] {i}/{len(files)}  {time.perf_counter() - t_all:.0f}s", flush=True)

    long = pd.DataFrame(rows)
    long.to_csv(OUT / "predictions_long.csv", index=False, encoding="utf-8-sig")

    # 宽表：每首歌 × 模型的 Top-1（便于人工核对）
    wide = long.pivot_table(index=["file", "title", "artist", "language", "source"],
                            columns="model", values="top1", aggfunc="first").reset_index()
    hit = long.pivot_table(index=["file", "title", "artist", "language", "source"],
                           columns="model", values="hit_top1", aggfunc="first").reset_index()
    hit.columns = [c if c in ("file", "title", "artist", "language", "source") else f"hit[{c}]"
                   for c in hit.columns]
    wide.merge(hit, on=["file", "title", "artist", "language", "source"], how="left") \
        .to_csv(OUT / "per_song.csv", index=False, encoding="utf-8-sig")

    summary = {
        "dataset": {
            "root": str(MP3_DIR), "csv": str(CSV_PATH), "n_songs": len(files),
            "target_label": TARGET,
            "meta_matched": int(long.drop_duplicates("file")["meta_matched"].sum()),
            "language_dist": dict(Counter(long.drop_duplicates("file")["language"])),
            "source_dist": dict(Counter(long.drop_duplicates("file")["source"])),
        },
        "protocol": "v1：前 30 秒 → 非重叠 3 秒切片 → 切片概率按曲目算术平均 → argmax",
        "models": summarize(long),
        "by_language": subgroup(long, "language"),
        "by_source": subgroup(long, "source"),
        "timing": {
            "total_sec": round(time.perf_counter() - t_all, 1),
            "song_sec_mean": round(float(long.drop_duplicates("file")["sec_song"].mean()), 3),
            "song_sec_median": round(float(long.drop_duplicates("file")["sec_song"].median()), 3),
            "song_sec_p90": round(float(long.drop_duplicates("file")["sec_song"].quantile(0.9)), 3),
            "song_sec_max": round(float(long.drop_duplicates("file")["sec_song"].max()), 3),
            "feat_sec_mean": round(float(long.drop_duplicates("file")["sec_feat"].mean()), 3),
            "feat_sec_per_kind": {k: round(v / len(files), 3) for k, v in feat.total_sec.items()},
            "note": ("sec_song 含该首 3 种特征提取（含 mp3 解码）与 7 个模型打分；"
                     "模型与特征器已预热，加载时间在 total_sec 之外"),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(f"[完成] 总耗时 {summary['timing']['total_sec']}s -> {OUT}", flush=True)
    return summary


# ---------------------------------------------------------------- 作图
def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def make_figures() -> None:
    plt = _style()
    fig_dir = OUT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    long = pd.read_csv(OUT / "predictions_long.csv", encoding="utf-8-sig")
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    models = list(summary["models"])
    colors = ["#2E5C8A" if summary["models"][m]["family"] == "GTZAN" else "#C0504D" for m in models]

    # f01 准确率 / Top-3 / 随机基线
    fig, ax = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(models))
    w = 0.38
    acc = [summary["models"][m]["top1_acc"] * 100 for m in models]
    top3 = [summary["models"][m]["top3_rate"] * 100 for m in models]
    rnd = [summary["models"][m]["random_baseline"] * 100 for m in models]
    ax.bar(x - w / 2, acc, w, label="Top-1 判为 Rock", color="#2E5C8A")
    ax.bar(x + w / 2, top3, w, label="Top-3 含 Rock", color="#8FB4D9")
    ax.scatter(x, rnd, marker="_", s=300, color="#C0504D", label="随机猜测基线", zorder=5)
    for xi, v in zip(x, acc):
        ax.text(xi - w / 2, v + 1.2, f"{v:.0f}", ha="center", fontsize=9)
    for xi, v in zip(x, top3):
        ax.text(xi + w / 2, v + 1.2, f"{v:.0f}", ha="center", fontsize=9, color="#555")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, ha="right")
    ax.set_ylabel("百分比 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("7 个模型在 100 首摇滚测试集上的识别表现")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "f01_accuracy.png", dpi=160)
    plt.close(fig)

    # f02 Top-1 预测类别分布
    fig, ax = plt.subplots(figsize=(11, 5.2))
    all_classes = {c for m in models for c in summary["models"][m]["pred_top1_dist"]}
    classes = sorted(all_classes, key=lambda c: -sum(
        summary["models"][m]["pred_top1_dist"].get(c, 0) for m in models))
    target_key = next((c for c in all_classes if c.lower() == TARGET), None)
    classes = [c for c in classes if c != target_key]
    keep = classes[:7] + ([target_key] if target_key else [])
    palette = plt.get_cmap("tab10").colors
    left = np.zeros(len(models))
    for idx, cls in enumerate(keep):
        vals = np.array([summary["models"][m]["pred_top1_dist"].get(cls, 0) for m in models], float)
        ax.barh(np.arange(len(models)), vals, left=left, label=cls,
                color=palette[idx % 10], edgecolor="white", linewidth=0.6)
        left += vals
    other = np.array([sum(v for k, v in summary["models"][m]["pred_top1_dist"].items()
                          if k not in keep) for m in models], float)
    if other.sum():
        ax.barh(np.arange(len(models)), other, left=left, label="其他", color="#BBBBBB",
                edgecolor="white", linewidth=0.6)
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels(models)
    ax.invert_yaxis()
    ax.set_xlabel("曲目数（共 100 首）")
    ax.set_title("各模型 Top-1 预测类别分布（越靠右段越接近真实摇滚）")
    ax.legend(ncol=min(9, len(keep) + 1), fontsize=8, loc="lower center",
              bbox_to_anchor=(0.5, -0.28), framealpha=0.9)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "f02_pred_distribution.png", dpi=160)
    plt.close(fig)

    # f03 P(rock) 分布
    fig, ax = plt.subplots(figsize=(11, 4.8))
    data = [long.loc[long["model"] == m, "p_rock"].values * 100 for m in models]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                    medianprops={"color": "#222", "linewidth": 1.4})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    rng = np.random.default_rng(0)
    for i, vals in enumerate(data):
        ax.scatter(i + 1 + rng.normal(0, 0.06, len(vals)), vals, s=7,
                   color=colors[i], alpha=0.45, zorder=3)
    ax.scatter(np.arange(1, len(models) + 1),
               [summary["models"][m]["random_baseline"] * 100 for m in models],
               marker="_", s=320, color="#C0504D", zorder=5, label="该类模型随机基线")
    ax.set_xticks(np.arange(1, len(models) + 1))
    ax.set_xticklabels(models, rotation=18, ha="right")
    ax.set_ylabel("P(Rock)  (%)")
    ax.set_ylim(-3, 103)
    ax.set_title("单曲 P(Rock) 分布：箱体＝四分位，散点＝单曲")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "f03_p_rock_box.png", dpi=160)
    plt.close(fig)

    # f04 逐曲命中热图
    mat = long.pivot_table(index="model", columns="file", values="hit_top1",
                           aggfunc="first").reindex(models)
    mat = mat[sorted(mat.columns, key=lambda c: -mat[c].sum())]
    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.imshow(mat.values.astype(float), aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels([f"{m}  ({summary['models'][m]['top1_acc'] * 100:.0f}%)" for m in models])
    ax.set_xlabel(f"{len(mat.columns)} 首曲目（按命中数降序排列）")
    ax.set_xticks([])
    ax.set_title("逐曲命中矩阵：绿＝判为 Rock，红＝判错")
    fig.tight_layout()
    fig.savefig(fig_dir / "f04_hit_heatmap.png", dpi=160)
    plt.close(fig)

    # f05 置信度 vs 准确率
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for m, c in zip(models, colors):
        s = summary["models"][m]
        ax.scatter(s["conf_top1_mean"] * 100, s["top1_acc"] * 100, s=90, color=c,
                   edgecolor="white", linewidth=1.2, zorder=3)
        ax.annotate(m, (s["conf_top1_mean"] * 100, s["top1_acc"] * 100),
                    textcoords="offset points", xytext=(6, 6), fontsize=8.5)
    ax.plot([0, 100], [0, 100], ls="--", lw=1, color="#AAA", label="准确率 = 置信度")
    ax.set_xlabel("平均 Top-1 置信度 (%)")
    ax.set_ylabel("Rock 准确率 (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_title("置信度与准确率：是否「自信但错」")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "f05_conf_vs_acc.png", dpi=160)
    plt.close(fig)

    # f06 跨模型一致性：每首歌被多少个模型判对
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    hit_mat = long.pivot_table(index="file", columns="model", values="hit_top1", aggfunc="first")
    counts = hit_mat.sum(axis=1).value_counts()
    xs = np.arange(0, len(models) + 1)
    vals = [int(counts.get(k, 0)) for k in xs]
    bars = ax.bar(xs, vals, color="#2E5C8A", width=0.62)
    for b, v in zip(bars, vals):
        if v:
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, str(v), ha="center", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xlabel(f"该曲被多少个模型判为 Rock（共 {len(models)} 个模型）")
    ax.set_ylabel("曲目数")
    ax.set_ylim(0, max(vals) * 1.18 + 1)
    ax.set_title("跨模型一致性：同一首歌在不同模型下的命中数")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "f06_model_agreement.png", dpi=160)
    plt.close(fig)

    # f07 计时：单首端到端分布 + 各模型纯打分耗时
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    per_song = long.drop_duplicates("file")[["file", "sec_song"]]
    axes[0].hist(per_song["sec_song"], bins=18, color="#2E5C8A", edgecolor="white")
    axes[0].axvline(per_song["sec_song"].mean(), color="#C0504D", ls="--", lw=1.3,
                    label=f"均值 {per_song['sec_song'].mean():.2f}s")
    axes[0].set_xlabel("单首端到端耗时 (s)")
    axes[0].set_ylabel("曲目数")
    axes[0].set_title("v1 单首耗时分布（3 种特征 + 7 模型）")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    score_ms = [summary["models"][m]["mean_sec_score"] * 1000 for m in models]
    axes[1].barh(models, score_ms, color=colors)
    for yi, v in enumerate(score_ms):
        axes[1].text(v + max(score_ms) * 0.015, yi, f"{v:.1f} ms", va="center", fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("单首纯打分耗时 (ms)")
    axes[1].set_title("各模型打分耗时（特征已就绪）")
    axes[1].set_xlim(0, max(score_ms) * 1.22)
    axes[1].grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "f07_timing.png", dpi=160)
    plt.close(fig)
    print(f"[图] 已生成 7 张 -> {fig_dir}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="rock 测试集：GTZAN vs FMA 模型对比评测")
    ap.add_argument("--limit", type=int, default=None, help="只评前 N 首（调试）")
    ap.add_argument("--figures-only", action="store_true", help="只重画图")
    args = ap.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    if not args.figures_only:
        evaluate(limit=args.limit)
    make_figures()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
