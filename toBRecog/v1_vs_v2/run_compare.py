"""v1 与 v2 采样策略对比批跑脚本。

对 toBRecog/mp3 下 13 首全长歌曲，分别用
  v1：predict.py 的前 30 秒 / 10 个 3 秒切片 / 等权平均
  v2：predict_v2.py 的结构感知三段采样 / 12 个 3 秒切片 / 置信度加权
跑同一份模型，记录逐曲结果、耗时与采样构成，并输出 CSV 与对比图。

用法：
    python toBRecog/v1_vs_v2/run_compare.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# 中文字体：Windows 上优先用微软雅黑，避免中文歌名变成方块
for _fam in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC"):
    try:
        font_manager.findfont(_fam, fallback_to_default=False)
        plt.rcParams["font.family"] = _fam
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

from src.common.config import load_config  # noqa: E402
from src.ml.predict import featurize, predict_scores  # noqa: E402
from src.ml.predict_v2 import predict_v2  # noqa: E402

# 复用同一个 Embedder 实例：每首歌 v1/v2 都会新建 Embedder，
# 若不复用则 13 首 × 2 次 = 26 次从磁盘加载 MERT 权重，耗时远超推理本身。
import src.ml.embedding as _embedding_mod  # noqa: E402

_ORIG_EMBEDDER = _embedding_mod.Embedder
_EMBEDDER_CACHE: dict = {}


def _cached_embedder(backbone, device=None, layers="last"):
    key = (backbone, device, layers)
    if key not in _EMBEDDER_CACHE:
        _EMBEDDER_CACHE[key] = _ORIG_EMBEDDER(backbone, device=device, layers=layers)
    return _EMBEDDER_CACHE[key]


_embedding_mod.Embedder = _cached_embedder

OUT = Path(__file__).resolve().parent
MP3_DIR = ROOT / "toBRecog" / "mp3"
FIG_DIR = OUT / "figures"
RAW_DIR = OUT / "raw"

ROUTES = [
    ("mert_l6_12_logreg", "runs/models/embed_mert95_L6-12_fma_logreg.joblib"),
    ("handcrafted_svm", "runs/models/handcrafted_fma_svm.joblib"),
]

# 人工粗标（仅用于观察趋势，非金标准；"—" 表示不判断）
REF = {
    "AC_DC - Rock N Roll Train": "Rock",
    "Keeno - Communications": "Electronic",
    "Logic - man i is": "Hip-Hop",
    "Lunak - Cherry Candy": "—",
    "Michael Jackson - Beat It": "Pop",
    "Michael Jackson - Whatever Happens": "Pop",
    "Radiohead - Fake Plastic Trees": "Rock",
    "Tobu & Michael Shynes - Return To The Wild": "Electronic",
    "周杰伦 - 青花瓷": "International",
    "方大同 - 1234567": "Soul-RnB",
    "方大同 - 每天每天": "Soul-RnB",
    "王菲 - 季候风": "International",
    "草东没有派对 - 空": "Rock",
}


def topk(scores: np.ndarray, labels: list[str], k: int = 3):
    order = np.argsort(scores)[::-1][:k]
    return [(labels[i], float(scores[i])) for i in order]


def run_v1(cfg, audio: Path, bundle: dict) -> dict:
    t0 = time.perf_counter()
    X = featurize(cfg, audio, bundle["kind"], bundle.get("backbone"),
                  bundle.get("layers", "last"))
    if X is None or X.shape[0] == 0:
        raise ValueError("v1 无法解码或音频过短")
    scores = predict_scores(bundle, X)
    sec = time.perf_counter() - t0
    return {"kind": bundle["kind"], "n_slices": int(X.shape[0]),
            "topk": topk(scores, list(bundle["labels"])),
            "scores": {k: v for k, v in zip(bundle["labels"], scores.tolist())},
            "sec": round(sec, 3)}


def run_v2(cfg, audio: Path, bundle: dict) -> dict:
    t0 = time.perf_counter()
    r = predict_v2(cfg, audio, bundle, topk=5)
    sec = time.perf_counter() - t0
    labels = r["labels"]
    return {"kind": bundle["kind"], "n_slices": r["n_slices"],
            "fallback": r["fallback"], "fallback_reason": r["fallback_reason"],
            "n_segments": r["n_segments"], "sequence": r["sequence"],
            "plans": r["plans"],
            "weights": [float(w) for w in r["weights"]],
            "conf": [float(c) for c in r["conf"]],
            "agreement": float(r["agreement"]),
            "group_top": [labels[i] for i in r["group_top"]],
            "group_scores": r["group_scores"].tolist(),
            "topk": [(labels[i], float(r["scores"][i])) for i in r["order"]],
            "scores": {lab: float(s) for lab, s in zip(labels, r["scores"])},
            "sec": round(sec, 3)}


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    if "--figures-only" in sys.argv:   # 只根据已有 CSV 重画图
        df = pd.read_csv(OUT / "per_song.csv", encoding="utf-8-sig")
        if "error" in df.columns:
            df = df[df["error"].isna()]
        make_figures(df)
        return 0

    cfg = load_config()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    songs = sorted(MP3_DIR.glob("*.mp3"))
    print(f"[批跑] 歌曲 {len(songs)} 首，路线 {len(ROUTES)} 条")

    rows: list[dict] = []
    for route, model_rel in ROUTES:
        import joblib

        model_path = ROOT / model_rel
        if not model_path.exists():
            print(f"[跳过] 模型不存在: {model_rel}")
            continue
        bundle = joblib.load(model_path)
        if bundle["kind"] != "handcrafted":
            from src.ml.embedding import Embedder

            _ = Embedder(bundle["backbone"], layers=bundle.get("layers", "last"))
            print(f"[预热] Embedder 已加载到 {_.device}（不计入单曲耗时）")
        print(f"\n=== 路线 {route}  模型 {model_path.name}  "
              f"（{bundle['kind']} / {bundle['dataset']} / {bundle['model_name']}）   "
              f"类别 {len(bundle['labels'])} ===")

        for i, audio in enumerate(songs, 1):
            stem = audio.stem
            try:
                v1 = run_v1(cfg, audio, bundle)
                v2 = run_v2(cfg, audio, bundle)
            except Exception as exc:
                print(f"[{i:>2}/{len(songs)}] {stem:<42} 失败 {type(exc).__name__}: {exc}")
                rows.append({"route": route, "song": stem, "error": str(exc)})
                continue

            raw_dir = RAW_DIR / route / stem
            raw_dir.mkdir(parents=True, exist_ok=True)
            (raw_dir / "v1.json").write_text(
                json.dumps(v1, ensure_ascii=False, indent=2), encoding="utf-8")
            (raw_dir / "v2.json").write_text(
                json.dumps(v2, ensure_ascii=False, indent=2), encoding="utf-8")

            plans = v2["plans"]
            cnt = {p["name"]: p["n_slices"] for p in plans}
            row = {
                "route": route,
                "song": stem,
                "ref_genre": REF.get(stem, "—"),
                "v1_top1": v1["topk"][0][0], "v1_p1": v1["topk"][0][1],
                "v1_top2": v1["topk"][1][0], "v1_p2": v1["topk"][1][1],
                "v1_top3": v1["topk"][2][0], "v1_p3": v1["topk"][2][1],
                "v1_n_slices": v1["n_slices"], "v1_sec": v1["sec"],
                "v2_top1": v2["topk"][0][0], "v2_p1": v2["topk"][0][1],
                "v2_top2": v2["topk"][1][0], "v2_p2": v2["topk"][1][1],
                "v2_top3": v2["topk"][2][0], "v2_p3": v2["topk"][2][1],
                "v2_n_slices": v2["n_slices"], "v2_sec": v2["sec"],
                "v2_fallback": v2["fallback"], "v2_agreement": v2["agreement"],
                "v2_n_segments": v2["n_segments"],
                "n_high": cnt.get("高能量段", 0), "n_mid": cnt.get("中能量段", 0),
                "n_first": cnt.get("首段", 0),
                "changed": v1["topk"][0][0] != v2["topk"][0][0],
            }
            rows.append(row)
            flag = "回退" if v2["fallback"] else f"一致性 {v2['agreement']:.2f}"
            mark = "→ 变" if row["changed"] else "  不变"
            print(f"[{i:>2}/{len(songs)}] {stem:<42} "
                  f"v1={v1['topk'][0][0]:<18}{v1['topk'][0][1] * 100:5.1f}%  "
                  f"v2={v2['topk'][0][0]:<18}{v2['topk'][0][1] * 100:5.1f}%  "
                  f"{mark}  {flag}  "
                  f"切片 {v1['n_slices']}/{v2['n_slices']}  "
                  f"耗时 {v1['sec']:.1f}/{v2['sec']:.1f}s")

    df = pd.DataFrame(rows)
    csv_path = OUT / "per_song.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n[批跑] 逐曲结果 -> {csv_path}")

    ok = df[df.get("error").isna()] if "error" in df.columns else df
    summary = {}
    for route, g in ok.groupby("route"):
        summary[route] = {
            "n_songs": int(len(g)),
            "fallback": int(g["v2_fallback"].sum()),
            "changed": int(g["changed"].sum()),
            "agreement_mean": float(g["v2_agreement"].mean()),
            "agreement_median": float(g["v2_agreement"].median()),
            "p1_v1_mean": float(g["v1_p1"].mean()),
            "p1_v2_mean": float(g["v2_p1"].mean()),
            "p1_v1_median": float(g["v1_p1"].median()),
            "p1_v2_median": float(g["v2_p1"].median()),
            "n_slices_v1": int(g["v1_n_slices"].sum()),
            "n_slices_v2": int(g["v2_n_slices"].sum()),
            "sec_v1_mean": float(g["v1_sec"].mean()),
            "sec_v2_mean": float(g["v2_sec"].mean()),
        }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    make_figures(ok)
    return 0


def make_figures(df: pd.DataFrame) -> None:
    plt.rcParams["figure.dpi"] = 150

    # 1) 逐曲一致性（v2）：段间 voting agreement
    g = df[df["route"] == "mert_l6_12_logreg"]
    if g.empty:
        g = df
    labels = [s if len(s) <= 22 else s[:20] + ".." for s in g["song"]]
    y = np.arange(len(g))

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#C44E52" if f else "#4C72B0" for f in g["v2_fallback"]]
    ax.barh(y, g["v2_agreement"], color=colors, height=0.62)
    ax.axvline(g["v2_agreement"].mean(), color="#333", ls="--", lw=1,
               label=f"mean = {g['v2_agreement'].mean():.2f}")
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("segment voting agreement (v2)")
    ax.set_title("v2 inter-section agreement per song (red = fallback to v1)")
    ax.legend(loc="lower right", fontsize=8)
    for yi, v in zip(y, g["v2_agreement"]):
        ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "f01_agreement.png")
    plt.close(fig)

    # 2) 置信度对比：v1 vs v2 的 top-1 概率
    fig, ax = plt.subplots(figsize=(9, 5))
    w = 0.38
    ax.barh(y - w / 2, g["v1_p1"], height=w, color="#8C8C8C", label="v1 (first 30 s)")
    ax.barh(y + w / 2, g["v2_p1"], height=w, color="#4C72B0", label="v2 (structure-weighted)")
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("top-1 probability")
    ax.set_title("Top-1 confidence: v1 vs v2")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "f02_confidence.png")
    plt.close(fig)

    # 3) 采样构成：高/中/首段切片数
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(y, g["n_high"], color="#C44E52", label="high-energy")
    ax.barh(y, g["n_mid"], left=g["n_high"], color="#DD8452", label="mid-energy")
    ax.barh(y, g["n_first"], left=g["n_high"] + g["n_mid"], color="#55A868", label="first section")
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlabel("number of 3 s slices")
    ax.set_title("v2 sampling composition per song (target 5/4/3 = 12)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "f03_slices.png")
    plt.close(fig)

    # 4) 耗时对比
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(y - w / 2, g["v1_sec"], height=w, color="#8C8C8C", label="v1")
    ax.barh(y + w / 2, g["v2_sec"], height=w, color="#4C72B0", label="v2")
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlabel("seconds per song")
    ax.set_title("Inference cost: v1 vs v2 (same model)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "f04_timing.png")
    plt.close(fig)

    # 5) 两条路线的 top-1 变化计数
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    routes = list(df["route"].unique())
    ch = [int(df[df["route"] == r]["changed"].sum()) for r in routes]
    keep = [int((df["route"] == r).sum()) - c for r, c in zip(routes, ch)]
    ax.bar(routes, keep, color="#55A868", label="unchanged")
    ax.bar(routes, ch, bottom=keep, color="#C44E52", label="changed")
    for i, (a, b) in enumerate(zip(keep, ch)):
        ax.text(i, a + b + 0.1, f"{a}+{b}", ha="center", fontsize=8)
    ax.set_ylabel("songs")
    ax.set_title("Top-1 label change by route")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "f05_label_change.png")
    plt.close(fig)
    print(f"[图表] 已写入 {FIG_DIR}")


if __name__ == "__main__":
    sys.exit(main())
