"""v2（结构感知多段采样 + 加权融合）在自建 rock 测试集上的评测，并与 v1 对比。

与 run_eval.py 的唯一差别是「取哪些切片、怎么聚合」：
    v1：前 30 秒 -> 10 片 -> 等权平均
    v2：结构分析 -> 高能量 15s/5 片(0.45) + 中能量 12s/4 片(0.35) + 首段 9s/3 片(0.20)
        -> 段内均值 -> 置信度修正 -> 归一化权重 -> 融合

结构分析按歌曲只做一次，7 个模型复用（predict_v2 支持传入 structure），
因此批处理成本与「单模型在线成本」分开记录。

用法：
    python selfmade_testset_eval/rock_testset_eval/v2/run_eval_v2.py
    python selfmade_testset_eval/rock_testset_eval/v2/run_eval_v2.py --limit 5
    python selfmade_testset_eval/rock_testset_eval/v2/run_eval_v2.py --figures-only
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

HERE = Path(__file__).resolve().parent        # v2 目录：本实验的输出位置
V1 = HERE.parent / "v1"                        # v1 目录：复用评测脚本与 v1 结果
if str(V1) not in sys.path:
    sys.path.insert(0, str(V1))

import run_eval as base  # noqa: E402  复用模型清单、元数据匹配、指标函数
from run_eval import MODELS, TARGET, canon, load_metadata, match_meta, subgroup, summarize, wilson_ci  # noqa: E402

PROJECT = base.PROJECT
OUT2 = HERE
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.common.config import load_config  # noqa: E402
from src.ml.predict_v2 import analyze_structure, get_embedder, predict_v2  # noqa: E402

BROKEN_STRUCT = {"n_segments": 0, "sequence": [], "duration": 0.0, "segments": []}


def _to_list(x):
    return x.tolist() if isinstance(x, np.ndarray) else x


def evaluate_v2(limit: int | None = None) -> dict:
    cfg = load_config()
    _, index = load_metadata()
    files = sorted(base.MP3_DIR.glob("*.mp3"))
    if limit:
        files = files[:limit]
    print(f"[数据] {len(files)} 个 mp3，目标类别 = {TARGET}（v2 引擎）", flush=True)

    bundles = {}
    for m in MODELS:
        bundles[m["tag"]] = joblib.load(PROJECT / "runs" / "models" / m["file"])
        print(f"[模型] {m['tag']:<18s} 类别={len(bundles[m['tag']]['labels'])} "
              f"dim={bundles[m['tag']]['dim']}", flush=True)

    rows: list[dict] = []
    raw_dir = OUT2 / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 预热：结构分析（numba 编译 / 导入）与 MERT 权重，避免算进第一首耗时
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

        # ---- 结构分析：每首歌只做一次，所有模型复用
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
                r = predict_v2(cfg, path, bundle, topk=5, structure=struct)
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
                    "top1": top1, "p_top1": float(scores[order[0]]), "p_rock": p_rock,
                    "top3": " / ".join(top3),
                    "hit_top1": top1.lower() == TARGET,
                    "hit_top3": any(lab.lower() == TARGET for lab in top3),
                    "fallback": bool(r["fallback"]),
                    "n_segments": r["n_segments"],
                    "agreement": float(r["agreement"]),
                    "weights": "/".join(f"{w:.3f}" for w in r["weights"]),
                    "plans": " | ".join(
                        f"{p['name']}:{p.get('start')}-{p.get('end')}s/{p.get('n_slices')}片"
                        for p in r["plans"]),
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
    long.to_csv(OUT2 / "predictions_long.csv", index=False, encoding="utf-8-sig")

    wide = long.pivot_table(index=["file", "title", "artist", "language", "source"],
                            columns="model", values="top1", aggfunc="first").reset_index()
    hit = long.pivot_table(index=["file", "title", "artist", "language", "source"],
                           columns="model", values="hit_top1", aggfunc="first").reset_index()
    hit.columns = [c if c in ("file", "title", "artist", "language", "source")
                   else f"hit[{c}]" for c in hit.columns]
    wide.merge(hit, on=["file", "title", "artist", "language", "source"], how="left") \
        .to_csv(OUT2 / "per_song.csv", index=False, encoding="utf-8-sig")

    per_song = long.drop_duplicates("file")
    summary = {
        "dataset": {
            "root": str(base.MP3_DIR), "csv": str(base.CSV_PATH), "n_songs": len(files),
            "target_label": TARGET,
            "meta_matched": int(per_song["meta_matched"].sum()),
        },
        "protocol": ("v2：结构分析 -> 高能量 15s/5片(0.45) + 中能量 12s/4片(0.35) + 首段 9s/3片(0.20)"
                     " -> 段内均值 -> 置信度修正 -> 归一化权重 -> 融合"),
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
    (OUT2 / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"[完成] 总耗时 {summary['timing']['total_sec']}s -> {OUT2}", flush=True)
    return summary


# ---------------------------------------------------------------- 对比 + 作图
def compare() -> dict:
    v1_long = pd.read_csv(V1 / "predictions_long.csv", encoding="utf-8-sig")
    v1_sum = json.loads((V1 / "summary.json").read_text(encoding="utf-8"))
    v2_long = pd.read_csv(OUT2 / "predictions_long.csv", encoding="utf-8-sig")
    v2_sum = json.loads((OUT2 / "summary.json").read_text(encoding="utf-8"))

    models = list(v2_sum["models"])
    out = {}
    for tag in models:
        a = v1_sum["models"][tag]
        b = v2_sum["models"][tag]
        joined = v1_long[v1_long["model"] == tag].set_index("file")[["hit_top1", "p_rock", "top1"]] \
            .join(v2_long[v2_long["model"] == tag].set_index("file")[["hit_top1", "p_rock", "top1"]],
                  lsuffix="_v1", rsuffix="_v2")
        h1 = joined["hit_top1_v1"].fillna(False).astype(bool)
        h2 = joined["hit_top1_v2"].fillna(False).astype(bool)
        out[tag] = {
            "family": a["family"],
            "acc_v1": a["top1_acc"], "acc_v2": b["top1_acc"],
            "delta_acc_pt": round((b["top1_acc"] - a["top1_acc"]) * 100, 1),
            "top3_v1": a["top3_rate"], "top3_v2": b["top3_rate"],
            "delta_top3_pt": round((b["top3_rate"] - a["top3_rate"]) * 100, 1),
            "p_rock_v1": a["p_rock_mean"], "p_rock_v2": b["p_rock_mean"],
            "conf_v1": a["conf_top1_mean"], "conf_v2": b["conf_top1_mean"],
            "fixed": int((~h1 & h2).sum()),
            "broken": int((h1 & ~h2).sum()),
            "both_right": int((h1 & h2).sum()),
            "both_wrong": int((~h1 & ~h2).sum()),
            "fallback_v2": b["n_songs"] and int(v2_long[v2_long["model"] == tag]["fallback"].sum()),
            "sec_v1_song": v1_sum["timing"]["song_sec_mean"],
            "sec_v2_online": v2_sum["timing"]["online_sec_mean"][tag],
            "sec_v2_batch": v2_sum["timing"]["song_batch_sec_mean"],
            "slices_v1": a["mean_slices"], "slices_v2": b["mean_slices"],
        }

    # 结构分析是否帮助"前奏偏差"曲目：以 v1 两强模型都没判对、v2 至少一个判对的曲目为例
    v2_sum["compare"] = out
    v2_sum["compare_meta"] = {
        "v1_protocol": v1_sum["protocol"],
        "v1_timing": v1_sum["timing"],
        "v2_timing": v2_sum["timing"],
        "v1_feat_sec_per_kind": v1_sum["timing"]["feat_sec_per_kind"],
    }
    (OUT2 / "summary.json").write_text(json.dumps(v2_sum, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    return v2_sum


def make_figures() -> None:
    plt = base._style()
    fig_dir = OUT2 / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    s = json.loads((OUT2 / "summary.json").read_text(encoding="utf-8"))
    models = list(s["models"])
    comp = s["compare"]
    colors = ["#2E5C8A" if s["models"][m]["family"] == "GTZAN" else "#C0504D" for m in models]

    # f01 v1 vs v2 准确率
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    x = np.arange(len(models))
    w = 0.36
    a1 = [comp[m]["acc_v1"] * 100 for m in models]
    a2 = [comp[m]["acc_v2"] * 100 for m in models]
    ax.bar(x - w / 2, a1, w, label="v1 前 30 秒等权", color="#8C8C8C")
    ax.bar(x + w / 2, a2, w, label="v2 结构加权", color="#2E5C8A")
    for xi, v1, v2, m in zip(x, a1, a2, models):
        d = comp[m]["delta_acc_pt"]
        ax.text(xi - w / 2, v1 + 1, f"{v1:.0f}", ha="center", fontsize=9, color="#555")
        ax.text(xi + w / 2, v2 + 1, f"{v2:.0f}", ha="center", fontsize=9)
        ax.text(xi, max(v1, v2) + 5.5, f"{d:+.0f}", ha="center", fontsize=9,
                color="#1F7A1F" if d > 0 else ("#B22222" if d < 0 else "#777"))
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, ha="right")
    ax.set_ylabel("Top-1 判为 Rock (%)")
    ax.set_ylim(0, 100)
    ax.set_title("同一测试集上 v1 与 v2 的 Top-1 准确率（数字为差值，单位 pt）")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "f01_v1_vs_v2_accuracy.png", dpi=160)
    plt.close(fig)

    # f02 逐曲翻转：变对 / 变错
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    fixed = [comp[m]["fixed"] for m in models]
    broken = [-comp[m]["broken"] for m in models]
    ax.barh(np.arange(len(models)), fixed, color="#2E8B57", label="v1 错 → v2 对")
    ax.barh(np.arange(len(models)), broken, color="#C0504D", label="v1 对 → v2 错")
    for yi, (f, b) in enumerate(zip(fixed, broken)):
        ax.text(f + 0.4, yi, f"+{f}", va="center", fontsize=8.5, color="#2E8B57")
        if b:
            ax.text(b - 0.4, yi, f"{b}", va="center", ha="right", fontsize=8.5, color="#C0504D")
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels(models)
    ax.invert_yaxis()
    ax.set_xlabel("曲目数")
    ax.set_title("采样策略切换带来的逐曲翻转（绿色为净收益来源）")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "f02_label_flips.png", dpi=160)
    plt.close(fig)

    # f03 逐曲 P(Rock) 迁移（最佳模型）
    v1_long = pd.read_csv(V1 / "predictions_long.csv", encoding="utf-8-sig")
    v2_long = pd.read_csv(OUT2 / "predictions_long.csv", encoding="utf-8-sig")
    best = max(models, key=lambda m: comp[m]["acc_v2"])
    j = v1_long[v1_long["model"] == best].set_index("file")[["p_rock", "hit_top1"]] \
        .join(v2_long[v2_long["model"] == best].set_index("file")[["p_rock", "hit_top1"]],
              lsuffix="_v1", rsuffix="_v2")
    j["hit_top1_v1"] = j["hit_top1_v1"].fillna(False).astype(bool)
    j["hit_top1_v2"] = j["hit_top1_v2"].fillna(False).astype(bool)
    fig, ax = plt.subplots(figsize=(6.6, 6.0))
    groups = {
        "v1 错 → v2 对": (~j["hit_top1_v1"]) & j["hit_top1_v2"],
        "v1 对 → v2 错": j["hit_top1_v1"] & (~j["hit_top1_v2"]),
        "都对": j["hit_top1_v1"] & j["hit_top1_v2"],
        "都错": (~j["hit_top1_v1"]) & (~j["hit_top1_v2"]),
    }
    palette = {"v1 错 → v2 对": "#2E8B57", "v1 对 → v2 错": "#C0504D",
               "都对": "#4C72B0", "都错": "#BBBBBB"}
    for name, mask in groups.items():
        ax.scatter(j.loc[mask, "p_rock_v1"] * 100, j.loc[mask, "p_rock_v2"] * 100,
                   s=34, color=palette[name], alpha=0.75, edgecolor="white",
                   linewidth=0.5, label=f"{name} ({int(mask.sum())})")
    ax.plot([0, 100], [0, 100], ls="--", lw=1, color="#999")
    ax.axhline(50, lw=0.7, color="#CCC")
    ax.axvline(50, lw=0.7, color="#CCC")
    ax.set_xlabel("v1 的 P(Rock) (%)")
    ax.set_ylabel("v2 的 P(Rock) (%)")
    ax.set_title(f"逐曲 P(Rock) 迁移（{best}）")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(fig_dir / "f03_p_rock_shift.png", dpi=160)
    plt.close(fig)

    # f04 计时：结构分析 + 单模型在线耗时，对照 v1 单首
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    struct_s = s["timing"]["struct_sec_mean"]
    sec_online = [s["timing"]["online_sec_mean"][m] for m in models]
    ax.bar(x, sec_online, 0.55, color="#4C72B0", label="v2 在线（结构分析 + 单模型）")
    for xi, v in zip(x, sec_online):
        ax.text(xi, v + 0.05, f"{v:.2f}s", ha="center", fontsize=9)
    ax.axhline(s["compare_meta"]["v1_timing"]["song_sec_mean"], ls="--", lw=1.3,
               color="#C0504D",
               label=f"v1 单首全流程 {s['compare_meta']['v1_timing']['song_sec_mean']:.2f}s")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, ha="right")
    ax.set_ylabel("单首耗时 (s)")
    ax.set_title(f"v2 单模型在线耗时（其中结构分析固定约 {struct_s:.2f}s/首）")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "f04_timing.png", dpi=160)
    plt.close(fig)

    # f05 采样行为：切片数分布 + 段间一致性分布
    per_song = v2_long.drop_duplicates("file")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    axes[0].hist(per_song["n_slices"], bins=np.arange(5.5, 13.5, 1), color="#2E5C8A",
                 edgecolor="white", rwidth=0.85)
    axes[0].set_xlabel("每首实际切片数")
    axes[0].set_ylabel("曲目数")
    axes[0].set_title(f"v2 采样片数（回退 {s['fallback']['songs_any_fallback']} 首）")
    axes[0].set_xticks(range(6, 13))
    axes[0].grid(axis="y", alpha=0.25)

    for j2, m in enumerate(models):
        vals = v2_long.loc[v2_long["model"] == m, "agreement"]
        axes[1].scatter(np.full(len(vals), j2) + np.random.default_rng(0).normal(0, 0.06, len(vals)),
                        vals * 100, s=6, alpha=0.35, color=colors[j2])
        axes[1].plot([j2 - 0.25, j2 + 0.25], [vals.mean() * 100] * 2, color="#222", lw=1.4)
    axes[1].set_xticks(range(len(models)))
    axes[1].set_xticklabels(models, rotation=20, ha="right", fontsize=8)
    axes[1].set_ylabel("段间一致性 (%)")
    axes[1].set_title("三段 Top-1 一致率（横线为均值）")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "f05_sampling_behaviour.png", dpi=160)
    plt.close(fig)

    # f06 置信度 / P(Rock) 变化
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for ax, key, title, scale in (
            (axes[0], "p_rock", "平均 P(Rock)", 100),
            (axes[1], "conf", "平均 Top-1 置信度", 100)):
        v1v = [comp[m][f"{key}_v1"] * scale for m in models]
        v2v = [comp[m][f"{key}_v2"] * scale for m in models]
        ax.bar(x - w / 2, v1v, w, label="v1", color="#8C8C8C")
        ax.bar(x + w / 2, v2v, w, label="v2", color="#2E5C8A")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("%")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("v2 是否让模型更「敢」判 Rock（左侧）且更自信（右侧）")
    fig.tight_layout()
    fig.savefig(fig_dir / "f06_confidence_shift.png", dpi=160)
    plt.close(fig)
    print(f"[图] 已生成 6 张 -> {fig_dir}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="rock 测试集：v2 结构加权推理评测 + 与 v1 对比")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--figures-only", action="store_true")
    args = ap.parse_args(argv)
    OUT2.mkdir(parents=True, exist_ok=True)
    if not args.figures_only:
        evaluate_v2(limit=args.limit)
        compare()
    make_figures()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
