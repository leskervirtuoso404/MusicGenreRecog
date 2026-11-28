"""v2.1a（高能量组 + 中能量组都同簇跨段取片）在自建 rock 测试集上的评测，并与 v1 / v2 对比。

三套推理口径共用同一批模型、同一批音频、同一个 3 秒切片长度：

    v1   ：前 30 秒 -> 10 片 -> 等权平均
    v2   ：高能量 15s/5片(0.45) + 中能量 12s/4片(0.35) + 首段 9s/3片(0.20)
    v2.1a：在 v2 的选段基础上，把高能量组 / 中能量组的切片分摊到同簇的所有段落
           （片数、3 秒切片、融合权重不变，只是采样位置从 1 处扩到 N 处）

结构分析每首只做一次，7 个模型复用，与 run_eval_v2.py 口径一致。

用法：
    python selfmade_testset_eval/rock_testset_eval/v2_1a/run_eval_v21a.py
    python selfmade_testset_eval/rock_testset_eval/v2_1a/run_eval_v21a.py --limit 5
    python selfmade_testset_eval/rock_testset_eval/v2_1a/run_eval_v21a.py --figures-only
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

HERE = Path(__file__).resolve().parent        # v2_1a 目录：本实验的输出位置
V1 = HERE.parent / "v1"                        # v1 结果与评测工具
V2 = HERE.parent / "v2"                        # v2 结果（对比基准）
for p in (V1,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_eval as base  # noqa: E402
from run_eval import MODELS, TARGET, load_metadata, match_meta, subgroup, summarize  # noqa: E402

PROJECT = base.PROJECT
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.common.config import load_config  # noqa: E402
from src.ml.predict_v2 import analyze_structure, get_embedder  # noqa: E402
from src.ml.predict_v21a import predict_v21a  # noqa: E402

BROKEN_STRUCT = {"n_segments": 0, "sequence": [], "duration": 0.0, "segments": []}


def _to_list(x):
    return x.tolist() if isinstance(x, np.ndarray) else x


def evaluate_v21a(limit: int | None = None) -> dict:
    cfg = load_config()
    _, index = load_metadata()
    files = sorted(base.MP3_DIR.glob("*.mp3"))
    if limit:
        files = files[:limit]
    print(f"[数据] {len(files)} 个 mp3，目标类别 = {TARGET}（v2.1a 引擎）", flush=True)

    bundles = {}
    for m in MODELS:
        bundles[m["tag"]] = joblib.load(PROJECT / "runs" / "models" / m["file"])
        print(f"[模型] {m['tag']:<18s} 类别={len(bundles[m['tag']]['labels'])} "
              f"dim={bundles[m['tag']]['dim']}", flush=True)

    rows: list[dict] = []
    raw_dir = HERE / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    t_warm = time.perf_counter()
    try:
        analyze_structure(files[0])
    except Exception:
        pass
    for m in MODELS:
        if m["kind"] != "handcrafted":
            get_embedder(bundles[m["tag"]]["backbone"], bundles[m["tag"]].get("layers", "last"))
    print(f"[预热] 结构分析 + embedding 权重就绪 {time.perf_counter() - t_warm:.1f}s"
          f"（不计入计时）", flush=True)

    t_all = time.perf_counter()
    for i, path in enumerate(files, 1):
        meta = match_meta(path.stem, index)
        record = {"file": path.name, **meta, "models": {}}
        t_song = time.perf_counter()

        t0 = time.perf_counter()
        struct_err = None
        try:
            struct = analyze_structure(path)
        except Exception as exc:
            struct = BROKEN_STRUCT
            struct_err = f"{type(exc).__name__}: {exc}"
        sec_struct = time.perf_counter() - t0
        record["structure"] = {
            "sec": round(sec_struct, 3),
            "n_segments": struct.get("n_segments"),
            "duration": struct.get("duration"),
            "sequence": struct.get("sequence"),
            "error": struct_err,
        }

        song_rows: list[dict] = []
        for m in MODELS:
            tag = m["tag"]
            bundle = bundles[tag]
            t_model = time.perf_counter()
            try:
                r = predict_v21a(cfg, path, bundle, topk=5, structure=struct)
                sec_model = time.perf_counter() - t_model
                labels = list(bundle["labels"])
                scores = np.asarray(r["scores"])
                order = np.argsort(scores)[::-1]
                top1 = labels[order[0]]
                top3 = [labels[j] for j in order[:3]]
                tgt_idx = next((j for j, lab in enumerate(labels) if lab.lower() == TARGET), None)
                p_rock = float(scores[tgt_idx]) if tgt_idx is not None else 0.0
                rec_model = {
                    "top1": top1, "top3": top3, "p_top1": float(scores[order[0]]),
                    "p_rock": p_rock, "n_slices": int(r["n_slices"]),
                    "n_positions": int(r["n_positions"]),
                    "n_segments": r["n_segments"], "fallback": bool(r["fallback"]),
                    "fallback_reason": r["fallback_reason"],
                    "weights": [float(w) for w in r["weights"]],
                    "raw_weights": [float(w) for w in r["raw_weights"]],
                    "conf": [float(c) for c in r["conf"]],
                    "agreement": float(r["agreement"]),
                    "group_top": [labels[j] for j in r["group_top"]],
                    "plans": r["plans"],
                    "sec_model": round(sec_model, 3),
                    "scores": {labels[j]: float(scores[j]) for j in order},
                }
                record["models"][tag] = rec_model
                song_rows.append({
                    "file": path.name, "title": meta["title"], "artist": meta["artist"],
                    "language": meta["language"], "source": meta["source"],
                    "meta_matched": meta["meta_matched"],
                    "model": tag, "family": m["family"], "kind": m["kind"],
                    "n_classes": len(labels), "n_slices": int(r["n_slices"]),
                    "n_positions": int(r["n_positions"]),
                    "top1": top1, "p_top1": float(scores[order[0]]), "p_rock": p_rock,
                    "top3": " / ".join(top3),
                    "hit_top1": top1.lower() == TARGET,
                    "hit_top3": any(lab.lower() == TARGET for lab in top3),
                    "fallback": bool(r["fallback"]),
                    "n_segments": r["n_segments"],
                    "agreement": float(r["agreement"]),
                    "weights": "/".join(f"{w:.3f}" for w in r["weights"]),
                    "plans": " | ".join(
                        "{}:{}窗/{} /{}片".format(
                            p["name"], len(p.get("parts", [])),
                            " ".join("{}-{}".format(q["start"], q["end"])
                                     for q in p.get("parts", [])),
                            p.get("n_slices")) for p in r["plans"]),
                    "sec_struct": round(sec_struct, 3),
                    "sec_model": round(sec_model, 3),
                    "sec_online": round(sec_struct + sec_model, 3),
                    "sec_score": round(sec_model, 3),
                })
            except Exception as exc:
                record["models"][tag] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"[失败] {path.name} / {tag}: {record['models'][tag]['error']}", flush=True)

        sec_song = time.perf_counter() - t_song
        for row in song_rows:
            row["sec_song"] = round(sec_song, 3)
        rows.extend(song_rows)
        record["timing"] = {"sec_song_batch": round(sec_song, 3),
                            "sec_struct": round(sec_struct, 3)}
        (raw_dir / f"{path.stem}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, default=_to_list), encoding="utf-8")
        if i % 5 == 0 or i == len(files):
            print(f"[进度] {i}/{len(files)}  {time.perf_counter() - t_all:.0f}s", flush=True)

    long = pd.DataFrame(rows)
    long.to_csv(HERE / "predictions_long.csv", index=False, encoding="utf-8-sig")

    wide = long.pivot_table(index=["file", "title", "artist", "language", "source"],
                            columns="model", values="top1", aggfunc="first").reset_index()
    hit = long.pivot_table(index=["file", "title", "artist", "language", "source"],
                           columns="model", values="hit_top1", aggfunc="first").reset_index()
    hit.columns = [c if c in ("file", "title", "artist", "language", "source")
                   else f"hit[{c}]" for c in hit.columns]
    wide.merge(hit, on=["file", "title", "artist", "language", "source"], how="left") \
        .to_csv(HERE / "per_song.csv", index=False, encoding="utf-8-sig")

    per_song = long.drop_duplicates("file")
    summary = {
        "dataset": {
            "root": str(base.MP3_DIR), "csv": str(base.CSV_PATH), "n_songs": len(files),
            "target_label": TARGET,
            "meta_matched": int(per_song["meta_matched"].sum()),
        },
        "protocol": ("v2.1a：v2 选段（高能量 15s/5片 0.45 + 中能量 12s/4片 0.35 + 首段 9s/3片 0.20）"
                     "基础上，把高能量组与中能量组的切片分摊到同簇（同 A/B/C 标签）的全部段落；"
                     "片数、3 秒切片、权重不变 -> 段内均值 -> 置信度修正 -> 加权融合"),
        "models": summarize(long),
        "by_language": subgroup(long, "language"),
        "by_source": subgroup(long, "source"),
        "fallback": {
            "songs_any_fallback": int(per_song["fallback"].sum()),
            "models_fallback": int(long["fallback"].sum()),
            "reasons": dict(Counter(str(x) for x in long.loc[long["fallback"], "model"])),
        },
        "structure": {
            "sec_mean": round(float(per_song["sec_struct"].mean()), 3),
            "sec_median": round(float(per_song["sec_struct"].median()), 3),
            "sec_max": round(float(per_song["sec_struct"].max()), 3),
            "n_segments_mean": round(float(per_song["n_segments"].astype(float).mean()), 2),
            "n_segments_min": int(per_song["n_segments"].astype(float).min()),
            "n_segments_max": int(per_song["n_segments"].astype(float).max()),
        },
        "sampling": {
            "n_slices_mean": round(float(per_song["n_slices"].mean()), 2),
            "n_slices_min": int(per_song["n_slices"].min()),
            "n_slices_max": int(per_song["n_slices"].max()),
            "n_positions_mean": round(float(per_song["n_positions"].mean()), 2),
            "n_positions_min": int(per_song["n_positions"].min()),
            "n_positions_max": int(per_song["n_positions"].max()),
            "agreement_mean": round(float(per_song["agreement"].mean()), 4),
        },
        "timing": {
            "total_sec": round(time.perf_counter() - t_all, 1),
            "song_batch_sec_mean": round(float(per_song["sec_song"].mean()), 3),
            "song_batch_sec_median": round(float(per_song["sec_song"].median()), 3),
            "song_batch_sec_p90": round(float(per_song["sec_song"].quantile(0.9)), 3),
            "struct_sec_mean": round(float(per_song["sec_struct"].mean()), 3),
            "online_sec_mean": {tag: round(float(part["sec_online"].mean()), 3)
                                for tag, part in long.groupby("model", sort=False)},
            "note": ("sec_song = 该首结构分析 + 7 模型（含各自特征提取与打分）；"
                     "sec_online = 结构分析 + 单个模型，代表线上单模型成本"),
        },
    }
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"[完成] 总耗时 {summary['timing']['total_sec']}s -> {HERE}", flush=True)
    return summary


# ---------------------------------------------------------------- 三方对比 + 作图
def compare() -> dict:
    v1_long = pd.read_csv(V1 / "predictions_long.csv", encoding="utf-8-sig")
    v1_sum = json.loads((V1 / "summary.json").read_text(encoding="utf-8"))
    v2_long = pd.read_csv(V2 / "predictions_long.csv", encoding="utf-8-sig")
    v2_sum = json.loads((V2 / "summary.json").read_text(encoding="utf-8"))
    v21a_long = pd.read_csv(HERE / "predictions_long.csv", encoding="utf-8-sig")
    v21a_sum = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))

    out = {}
    for tag in v21a_sum["models"]:
        a, b, c = v1_sum["models"][tag], v2_sum["models"][tag], v21a_sum["models"][tag]
        j = v2_long[v2_long["model"] == tag].set_index("file")[["hit_top1", "p_rock"]] \
            .join(v21a_long[v21a_long["model"] == tag].set_index("file")[["hit_top1", "p_rock"]],
                  lsuffix="_v2", rsuffix="_v21a")
        h2 = j["hit_top1_v2"].fillna(False).astype(bool)
        h3 = j["hit_top1_v21a"].fillna(False).astype(bool)
        out[tag] = {
            "family": a["family"],
            "acc_v1": a["top1_acc"], "acc_v2": b["top1_acc"], "acc_v21a": c["top1_acc"],
            "delta_v21a_vs_v2_pt": round((c["top1_acc"] - b["top1_acc"]) * 100, 1),
            "top3_v1": a["top3_rate"], "top3_v2": b["top3_rate"], "top3_v21a": c["top3_rate"],
            "p_rock_v2": b["p_rock_mean"], "p_rock_v21a": c["p_rock_mean"],
            "fixed": int((~h2 & h3).sum()), "broken": int((h2 & ~h3).sum()),
            "both_right": int((h2 & h3).sum()), "both_wrong": int((~h2 & ~h3).sum()),
            "slices_v2": b["mean_slices"], "slices_v21a": c["mean_slices"],
            "sec_v2_online": v2_sum["timing"]["online_sec_mean"][tag],
            "sec_v21a_online": v21a_sum["timing"]["online_sec_mean"][tag],
        }

    per = v21a_long.drop_duplicates("file")
    v2_per = v2_long.drop_duplicates("file")
    v21a_sum["compare"] = out
    v21a_sum["compare_meta"] = {
        "v1_protocol": v1_sum["protocol"],
        "v2_protocol": v2_sum["protocol"],
        "v2_sampling": v2_sum["sampling"],
        "v2_timing": v2_sum["timing"],
        "v21a_timing": v21a_sum["timing"],
        "v1_timing": v1_sum["timing"],
        "positions": {
            "v2_mean_slices": round(float(v2_per["n_slices"].mean()), 2),
            "v21a_mean_slices": round(float(per["n_slices"].mean()), 2),
            "v21a_mean_positions": round(float(per["n_positions"].mean()), 2),
        },
    }
    (HERE / "summary.json").write_text(json.dumps(v21a_sum, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    return v21a_sum


def make_figures() -> None:
    plt = base._style()
    fig_dir = HERE / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    s = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    models = list(s["models"])
    comp = s["compare"]
    x = np.arange(len(models))
    w = 0.26

    # f01 v1 / v2 / v2.1a 准确率
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    a1 = [comp[m]["acc_v1"] * 100 for m in models]
    a2 = [comp[m]["acc_v2"] * 100 for m in models]
    a3 = [comp[m]["acc_v21a"] * 100 for m in models]
    ax.bar(x - w, a1, w, label="v1 前 30 秒等权", color="#9A9A9A")
    ax.bar(x, a2, w, label="v2 单段选窗", color="#2E5C8A")
    ax.bar(x + w, a3, w, label="v2.1a 两组同簇跨段", color="#D98A2B")
    for xi, v, m in zip(x, a3, models):
        d = comp[m]["delta_v21a_vs_v2_pt"]
        ax.text(xi + w, v + 1.2, f"{v:.0f}", ha="center", fontsize=8.5)
        ax.text(xi + w, min(96, v + 6.5), f"{d:+.0f}", ha="center", fontsize=8,
                color="#1F7A1F" if d > 0 else ("#B22222" if d < 0 else "#777"))
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, ha="right")
    ax.set_ylabel("Top-1 判为 Rock (%)")
    ax.set_ylim(0, 100)
    ax.set_title("v1 / v2 / v2.1a 的 Top-1 准确率（v2.1a 上方数字为相对 v2 的差值，单位 pt）")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "f01_three_way_accuracy.png", dpi=160)
    plt.close(fig)

    # f02 v2 -> v2.1a 逐曲翻转
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    fixed = [comp[m]["fixed"] for m in models]
    broken = [-comp[m]["broken"] for m in models]
    ax.barh(np.arange(len(models)), fixed, color="#2E8B57", label="v2 错 → v2.1a 对")
    ax.barh(np.arange(len(models)), broken, color="#C0504D", label="v2 对 → v2.1a 错")
    for yi, (f, b) in enumerate(zip(fixed, broken)):
        ax.text(f + 0.3, yi, f"+{f}", va="center", fontsize=8.5, color="#2E8B57")
        if b:
            ax.text(b - 0.3, yi, f"{b}", va="center", ha="right", fontsize=8.5, color="#C0504D")
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels(models)
    ax.invert_yaxis()
    ax.set_xlabel("曲目数")
    ax.set_title("v2 → v2.1a 的逐曲翻转（绿色为净收益来源）")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "f02_label_flips.png", dpi=160)
    plt.close(fig)

    # f03 采样行为：位置数 + 片数
    v21a_long = pd.read_csv(HERE / "predictions_long.csv", encoding="utf-8-sig")
    v2_long = pd.read_csv(V2 / "predictions_long.csv", encoding="utf-8-sig")
    per = v21a_long.drop_duplicates("file")
    per2 = v2_long.drop_duplicates("file")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4))
    bins = np.arange(2.5, 14.5, 1)
    axes[0].hist([per2["n_slices"], per["n_slices"]], bins=bins, label=["v2", "v2.1a"],
                 color=["#2E5C8A", "#D98A2B"], edgecolor="white", rwidth=0.9)
    axes[0].set_xlabel("每首切片数")
    axes[0].set_ylabel("曲目数")
    axes[0].set_title(f"切片数：v2 均值 {per2['n_slices'].mean():.2f} → "
                      f"v2.1a 均值 {per['n_slices'].mean():.2f}")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].hist(per["n_positions"], bins=np.arange(1.5, 14.5, 1), color="#D98A2B",
                 edgecolor="white", rwidth=0.9)
    axes[1].set_xlabel("每首采样位置数（不同窗口）")
    axes[1].set_ylabel("曲目数")
    axes[1].set_title(f"v2.1a 采样位置数均值 {per['n_positions'].mean():.2f}（v2 恒为 3）")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "f03_sampling_behaviour.png", dpi=160)
    plt.close(fig)

    # f04 计时
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    sec_v2 = [comp[m]["sec_v2_online"] for m in models]
    sec_v21a = [comp[m]["sec_v21a_online"] for m in models]
    ax.bar(x - w / 1.6, sec_v2, w, label="v2 在线（结构 + 单模型）", color="#2E5C8A")
    ax.bar(x + w / 1.6, sec_v21a, w, label="v2.1a 在线", color="#D98A2B")
    for xi, v in zip(x, sec_v21a):
        ax.text(xi + w / 1.6, v + 0.04, f"{v:.2f}s", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, ha="right")
    ax.set_ylabel("单首耗时 (s)")
    ax.set_title("v2 与 v2.1a 的单模型在线耗时")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "f04_timing.png", dpi=160)
    plt.close(fig)
    print(f"[图] 已生成 4 张 -> {fig_dir}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="rock 测试集：v2.1a 两组同簇跨段推理评测 + 三方对比")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--figures-only", action="store_true")
    args = ap.parse_args(argv)
    HERE.mkdir(parents=True, exist_ok=True)
    if not args.figures_only:
        evaluate_v21a(limit=args.limit)
        compare()
    make_figures()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
