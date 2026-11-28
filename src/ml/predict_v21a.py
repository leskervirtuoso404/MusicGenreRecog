"""M4-v2.1a：在 v2 的选段框架上，把切片跨段分摊到同一簇的多个段落。

与 predict_v2 的唯一差别是"切片落在哪里"：

    v2   ：高能量 15s/5 片、中能量 12s/4 片、首段 9s/3 片，
           每一组的切片全部压在某一个段落内部的连续窗口里
    v2.1a：高能量组、中能量组把同样多的切片，按"可容纳切片数"分摊到与锚点段
           同一簇（同 A/B/C 标签）的所有段落上；首段保持单段语义

切片长度（3 秒）、片数（5/4/3）、总采样时长（36 秒）、融合权重全部不变，
模型无需重训，因此可以与 v2 做逐项对照。

两条安全约束：
    1. 不同组之间不会采样到重复区间（用 used_spans 逐组扣除）；
    2. 若中能量锚点与高能量锚点同簇，中能量改选能量最接近全曲中位数且
       不同簇的段，避免两组覆盖同一批材料。

v2.1b（只摊中能量组的变体）见 src/ml/predict_v21b.py。

【定位】参数调整测试，不推荐作为正式推理方法。100 首摇滚自建集上与 v2 基本持平
（Top-1 +0.14 pt、Top-3 −3.7 pt），正式推理仍推荐 predict_v2。

用法：
    python -m src.ml.predict_v21a --audio song.mp3 --dry-run
    python -m src.ml.predict_v21a --audio song.mp3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from src.common.audio import load
from src.common.config import Config, load_config
from src.ml.predict_v2 import (
    GROUP_SPECS,
    MARGIN,
    MIN_GROUP,
    _weighted_median,
    analyze_structure,
    featurize_embedding,
    featurize_handcrafted,
    fuse,
    plan_window,
    slice_proba,
)


# ---------------------------------------------------------------- 区间工具

def _free_intervals(lo: float, hi: float, used: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """从 [lo, hi] 中扣除已被占用的区间，返回剩余可用区段（按长度降序）。"""
    parts = [(lo, hi)]
    for a, b in used:
        nxt = []
        for x, y in parts:
            if b <= x or a >= y:
                nxt.append((x, y))
                continue
            if x < a:
                nxt.append((x, min(a, y)))
            if b < y:
                nxt.append((max(b, x), y))
        parts = nxt
    parts = [(x, y) for x, y in parts if y - x >= 1e-6]
    return sorted(parts, key=lambda t: -(t[1] - t[0]))


def _capacity(seg: dict, seg_seconds: float) -> tuple[float, int]:
    """段内可用边距与该段最多能放几片（与 v2 的 plan_window 口径一致）。"""
    dur = float(seg["end"] - seg["start"])
    margin = MARGIN if dur >= seg_seconds + 2 * MARGIN else 0.0
    return margin, int(np.floor((dur - 2 * margin) / seg_seconds + 1e-6))


def _largest_remainder(n: int, caps: dict[int, int]) -> dict[int, int]:
    """按容量比例分配 n 片，尾数用最大余数法补齐。"""
    total = sum(caps.values())
    if n <= 0 or total <= 0:
        return {}
    raw = {i: n * c / total for i, c in caps.items()}
    alloc = {i: int(np.floor(v)) for i, v in raw.items()}
    rest = n - sum(alloc.values())
    for i in sorted(raw, key=lambda k: (-(raw[k] - alloc[k]), -caps[k], k))[:max(0, rest)]:
        alloc[i] += 1
    return {i: k for i, k in alloc.items() if k > 0}


def _allocate(n: int, caps: dict[int, int], must: int | None) -> dict[int, int]:
    """先保证锚点段至少 1 片，其余按容量比例分配。"""
    if must is None or must not in caps or n <= 1:
        return _largest_remainder(n, caps)
    left = {i: c - (1 if i == must else 0) for i, c in caps.items()}
    left = {i: c for i, c in left.items() if c > 0}
    alloc = {must: 1}
    for i, k in _largest_remainder(min(n - 1, sum(left.values())), left).items():
        alloc[i] = alloc.get(i, 0) + k
    return alloc


# ---------------------------------------------------------------- 采样计划

def _parts_of(seg: dict, k: int, seg_seconds: float, margin: float,
              intervals: list[tuple[float, float]] | None = None) -> list[dict]:
    """在段（或其剩余的可用区段）内居中放置 k 片，返回 1~N 个连续子窗口。"""
    blocks = intervals or [(seg["start"] + margin, seg["end"] - margin)]
    center = 0.5 * (seg["start"] + seg["end"])
    parts: list[dict] = []
    placed = 0
    for x, y in blocks:
        if placed >= k:
            break
        cap = int(np.floor((y - x) / seg_seconds + 1e-6))
        take = min(k - placed, cap)
        if take <= 0:
            continue
        length = take * seg_seconds
        start = max(x, min(center - 0.5 * length, y - length))
        parts.append({"start": round(start, 2), "end": round(start + length, 2), "n_slices": take})
        placed += take
    return parts


def _pack(name: str, group: dict, parts: list[dict], weight: float,
          pool: list[int] | None = None) -> dict:
    seg = group["seg"]
    return {
        "name": name,
        "seg_index": group["seg_index"],
        "seg_start": seg["start"],
        "seg_end": seg["end"],
        "seg_duration": seg["duration"],
        "rms_db": seg["rms_db"],
        "start": min(p["start"] for p in parts),
        "end": max(p["end"] for p in parts),
        "n_slices": sum(p["n_slices"] for p in parts),
        "weight": weight,
        "parts": parts,
        "pool_segments": pool if pool is not None else [group["seg_index"]],
    }


def plan_single(group: dict, seg_seconds: float,
                used: list[tuple[float, float]] | None = None) -> dict | None:
    """单段开窗；无占用时与 predict_v2.plan_window 完全一致。"""
    if not used:
        plan = plan_window(group, seg_seconds)
        if plan is None:
            return None
        return {**plan, "parts": [{"start": plan["start"], "end": plan["end"],
                                   "n_slices": plan["n_slices"]}],
                "pool_segments": [group["seg_index"]]}

    seg = group["seg"]
    margin, _ = _capacity(seg, seg_seconds)
    free = _free_intervals(seg["start"] + margin, seg["end"] - margin, used)
    if not free or free[0][1] - free[0][0] < MIN_GROUP:
        return None
    n = min(group["max_slices"], sum(int(np.floor((y - x) / seg_seconds + 1e-6))
                                     for x, y in free))
    if n <= 0:
        return None
    parts = _parts_of(seg, n, seg_seconds, margin, free)
    if not parts:
        return None
    return _pack(group["name"], group, parts, group["weight"])


def plan_pooled(group: dict, segments: list[dict], seg_seconds: float,
                used: list[tuple[float, float]]) -> dict | None:
    """把该组的切片预算分摊到同簇的所有段落；同簇只有一个可用段时退化为单段。"""
    label = group["seg"].get("label")
    if label is None:
        return None

    caps: dict[int, int] = {}
    margins: dict[int, float] = {}
    frees: dict[int, list[tuple[float, float]]] = {}
    for i, seg in enumerate(segments):
        if seg.get("label") != label:
            continue
        margin, _ = _capacity(seg, seg_seconds)
        free = _free_intervals(seg["start"] + margin, seg["end"] - margin, used)
        cap = sum(int(np.floor((y - x) / seg_seconds + 1e-6)) for x, y in free)
        if cap >= 1:
            caps[i], margins[i], frees[i] = cap, margin, free

    if len(caps) <= 1:
        return None
    if sum((segments[i]["end"] - segments[i]["start"]) - 2 * margins[i] for i in caps) < MIN_GROUP:
        return None

    n = min(group["max_slices"], sum(caps.values()))
    must = group["seg_index"] if group["seg_index"] in caps else None
    alloc = _allocate(n, caps, must)

    parts: list[dict] = []
    for i in sorted(alloc):
        parts.extend(_parts_of(segments[i], alloc[i], seg_seconds, margins[i], frees[i]))
    if not parts:
        return None
    return _pack(group["name"], group, parts, group["weight"], pool=sorted(alloc))


def select_groups_v21a(segments: list[dict]) -> list[dict]:
    """与 v2 相同的三组；仅当"中能量段"与"高能量段"同簇时改选一个不同的簇。"""
    song_db = _weighted_median([s["rms_db"] for s in segments],
                               [s["duration"] for s in segments])
    eligible = [i for i, s in enumerate(segments) if s["duration"] >= 8.0]
    pool = eligible or list(range(len(segments)))

    hi = max(pool, key=lambda i: segments[i]["rms_db"])
    rest = [i for i in range(len(segments)) if i != hi]
    if not rest:
        return [{"name": GROUP_SPECS[0][0], "seg_index": hi, "seg": segments[hi],
                 "need": GROUP_SPECS[0][1], "max_slices": GROUP_SPECS[0][2],
                 "weight": GROUP_SPECS[0][3]}]

    hi_label = segments[hi].get("label")
    others = [i for i in rest if segments[i].get("label") != hi_label] or rest
    mid = min(others, key=lambda i: abs(segments[i]["rms_db"] - song_db))

    picks: list[tuple[int, tuple]] = [(hi, GROUP_SPECS[0]), (mid, GROUP_SPECS[1])]
    if 0 not in (hi, mid):
        picks.append((0, GROUP_SPECS[2]))

    return [
        {"name": name, "seg_index": idx, "seg": segments[idx],
         "need": need, "max_slices": n, "weight": w}
        for idx, (name, need, n, w) in picks
    ]


def plan_groups(groups: list[dict], segments: list[dict], seg_seconds: float) -> list[dict]:
    """先给首段开窗（保住"开场"语义），再把高能量 / 中能量组跨段分摊。

    逐组扣除已用区间，保证不同组不会采样到同一段音频；因此首段所在的段落
    不会再被高能量组的候选池重复使用。
    """
    first = GROUP_SPECS[2][0]
    order = sorted(range(len(groups)), key=lambda i: (groups[i]["name"] != first, i))

    plans: dict[int, dict] = {}
    used: list[tuple[float, float]] = []
    for i in order:
        g = groups[i]
        plan = None
        if g["name"] != first:
            plan = plan_pooled(g, segments, seg_seconds, used)
        plan = plan or plan_single(g, seg_seconds, used)
        if plan is None:
            continue
        plans[i] = plan
        used.extend((p["start"], p["end"]) for p in plan["parts"])
    return [plans[i] for i in range(len(groups)) if i in plans]


def build_spans_v21a(plans: list[dict], seg_seconds: float) -> tuple[list[tuple], list[int]]:
    """展开成具体切片区间，并记录每片属于哪一组。"""
    spans: list[tuple[float, float]] = []
    owner: list[int] = []
    for gi, g in enumerate(plans):
        for part in g["parts"]:
            for k in range(part["n_slices"]):
                a = part["start"] + k * seg_seconds
                spans.append((a, a + seg_seconds))
                owner.append(gi)
    return spans, owner


# ---------------------------------------------------------------- 主流程

def _predict(cfg: Config, audio: Path, bundle: dict, topk: int = 3,
             dry_run: bool = False, structure: dict | None = None,
             plan_fn=None) -> dict:
    """v2.1 系列的公共主流程；plan_fn 决定"切片怎么摊"，默认两组都跨段分摊。"""
    plan_fn = plan_fn or plan_groups
    t0 = time.perf_counter()
    seg_seconds = float(cfg["audio.segment_seconds"])
    labels = list(bundle.get("labels") or [])

    info: dict = {"file": str(audio), "fallback": False, "fallback_reason": None,
                  "plans": [], "n_segments": None, "sequence": None, "duration": None}

    plans: list[dict] = []
    try:
        st = structure or analyze_structure(audio)
        info.update(n_segments=st["n_segments"], sequence=st["sequence"],
                    duration=st["duration"])
        groups = select_groups_v21a(st["segments"])
        if len(groups) < 2:
            raise ValueError("可用代表段少于 2 个")
        plans = plan_fn(groups, st["segments"], seg_seconds)
        if len(plans) < 2:
            raise ValueError("不足 2 个段能取出有效窗口")
        total_w = sum(p["weight"] for p in plans)
        for p in plans:
            p["weight"] = round(p["weight"] / total_w, 3)
        info["plans"] = plans
    except Exception as exc:
        info["fallback"] = True
        info["fallback_reason"] = f"{type(exc).__name__}: {exc}"
        plans = []

    if dry_run:
        info["n_slices"] = sum(p["n_slices"] for p in plans)
        info["n_positions"] = sum(len(p["parts"]) for p in plans)
        info["elapsed"] = round(time.perf_counter() - t0, 2)
        return info

    sr = int(cfg["audio.sample_rate"])
    if info["fallback"]:
        from src.ml.predict import featurize

        X = featurize(cfg, audio, bundle["kind"], bundle.get("backbone"),
                      bundle.get("layers", "last"))
        if X is None or X.shape[0] == 0:
            raise ValueError(f"无法解码或音频过短: {audio}")
        owner = [0] * X.shape[0]
        weights = [1.0]
        info["plans"] = [{"name": "回退前30秒", "start": 0.0,
                          "end": round(X.shape[0] * seg_seconds, 2),
                          "n_slices": int(X.shape[0]), "weight": 1.0,
                          "parts": [{"start": 0.0, "end": round(X.shape[0] * seg_seconds, 2),
                                     "n_slices": int(X.shape[0])}],
                          "pool_segments": []}]
    else:
        spans, owner = build_spans_v21a(plans, seg_seconds)
        if bundle["kind"] == "handcrafted":
            y = load(audio, sr=sr, max_seconds=None)
            if y is None:
                raise ValueError(f"无法解码: {audio}")
            X = featurize_handcrafted(cfg, y, sr, spans)
        else:
            X = featurize_embedding(cfg, audio, bundle, spans)
        if X is None or X.shape[0] != len(spans):
            raise ValueError(f"切片特征提取失败: {audio}")
        weights = [p["weight"] for p in plans]

    if X.shape[1] != bundle["dim"]:
        raise ValueError(f"特征维度不匹配：模型期望 {bundle['dim']}，实际 {X.shape[1]}")

    proba = slice_proba(bundle, X)
    group_probas = [proba[[i for i, o in enumerate(owner) if o == gi]].mean(axis=0)
                    for gi in range(len(weights))]
    fused = fuse(group_probas, weights)

    order = np.argsort(fused["scores"])[::-1][: max(1, topk)]
    return {**info, "labels": labels, "X_rows": int(X.shape[0]),
            "n_slices": int(X.shape[0]),
            "n_positions": sum(len(p["parts"]) for p in info["plans"]),
            **fused,
            "order": [int(i) for i in order],
            "elapsed": round(time.perf_counter() - t0, 2)}


def predict_v21a(cfg: Config, audio: Path, bundle: dict, topk: int = 3,
                 dry_run: bool = False, structure: dict | None = None) -> dict:
    """v2.1a：高能量组与中能量组都按同簇跨段分摊。"""
    return _predict(cfg, audio, bundle, topk=topk, dry_run=dry_run,
                    structure=structure, plan_fn=plan_groups)


def fmt(value: float) -> str:
    return f"{value * 100:6.2f}%"


def _print_plan(r: dict, title: str = "v2.1a：同簇跨段，3 秒切片") -> None:
    if r["fallback"]:
        print(f"结构    不可用 -> 回退 v1（{r['fallback_reason']}）")
    else:
        print(f"结构    {r['n_segments']} 段   序列 {r['sequence']}")
    print(f"采样计划（{title}）")
    head = (f"{'#':>2}  {'组':<8}{'锚段':>4}  {'池':>3}{'子窗':>5}{'切片':>5}"
            f"{'权重':>7}  子窗区间")
    print(head)
    print("-" * 96)
    for i, p in enumerate(r["plans"], 1):
        span = " ".join(f"{q['start']:.1f}-{q['end']:.1f}({q['n_slices']})" for q in p["parts"])
        print(f"{i:>2}  {p['name']:<8}{p.get('seg_index', '-'):>4}"
              f"{len(p.get('pool_segments', [])):>3}{len(p['parts']):>5}"
              f"{p['n_slices']:>5}{p['weight']:>7.2f}  {span}")
    print("-" * 96)
    print(f"切片总数 {r.get('n_slices', 0)}    采样位置数 {r.get('n_positions', 0)}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M4-v2.1a：同簇跨段采样 + 加权融合推理")
    ap.add_argument("--audio", default=None, help="待识别音频文件路径")
    ap.add_argument("--model-path", default=None,
                    help="默认 runs/models/handcrafted_fma_svm.joblib")
    ap.add_argument("--config", default=None)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--json", default=None, help="把完整结果写入 JSON")
    ap.add_argument("--dry-run", action="store_true",
                    help="只输出采样计划，不加载模型（用于检查切片是否合理）")
    args = ap.parse_args(argv)

    if not args.audio:
        sys.exit("需要 --audio 指定音频文件")
    audio = Path(args.audio)
    if not audio.exists():
        sys.exit(f"找不到音频文件 {audio}")

    cfg = load_config(args.config)

    if args.dry_run:
        r = predict_v21a(cfg, audio, {"labels": [], "dim": 0, "kind": "handcrafted"},
                         topk=args.topk, dry_run=True)
        _print_plan(r)
        return 0

    import joblib

    models_dir = cfg.path("runs") / "models"
    model_path = Path(args.model_path) if args.model_path else models_dir / "handcrafted_fma_svm.joblib"
    if not model_path.exists():
        sys.exit(f"找不到模型 {model_path}，请先运行 train-baseline 或指定 --model-path")

    bundle = joblib.load(model_path)
    try:
        r = predict_v21a(cfg, audio, bundle, topk=args.topk)
    except ValueError as exc:
        sys.exit(str(exc))

    print(f"文件     {audio}")
    print(f"模型     {model_path.name}")
    print(f"       （特征 {bundle['kind']} / 数据集 {bundle['dataset']} / {bundle['model_name']}）")
    _print_plan(r)
    print("预测结果：")
    for rank, i in enumerate(r["order"], 1):
        print(f"  {rank}. {r['labels'][i]:<14s} {fmt(r['scores'][i])}")
    print(f"耗时     {r['elapsed']:.2f}s")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "file": r["file"], "fallback": r["fallback"],
            "fallback_reason": r["fallback_reason"],
            "n_segments": r["n_segments"], "sequence": r["sequence"],
            "plans": r["plans"], "weights": [float(x) for x in r["weights"]],
            "conf": [float(x) for x in r["conf"]], "agreement": r["agreement"],
            "scores": {lab: float(s) for lab, s in zip(r["labels"], r["scores"])},
            "elapsed": r["elapsed"],
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"结果已写入 {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
