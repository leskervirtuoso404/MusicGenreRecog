"""M4-v2.1b：v2.1a 的保守变体 —— 只把中能量组的切片跨段分摊。

与 v2.1a 的差别只有一处：

    v2.1a：高能量组（0.45）与中能量组（0.35）都把切片分摊到同簇的所有段落
    v2.1b：高能量组保持 15 s / 5 片的连续单窗口（最强的摇滚证据不被摊薄），
           只有中能量组（0.35）跨段分摊；首段（0.20）仍是单段 9 s / 3 片

切片长度（3 秒）、片数（5/4/3）、融合权重、选段规则全部沿用 v2.1a，
模型无需重训，可与 v2 / v2.1a 逐项对照。

处理顺序：高能量组（单窗口）→ 首段（保住"开场"语义）→ 中能量组（跨段分摊），
逐组扣除已用区间，保证三组不会采样到同一段音频。高能量组必须第一个开窗，
这样它走的是无占用分支，与 v2 的 plan_window 逐项一致（短段落时取消边距、
尽量取满 5 片）；若把它排在首段之后，会因"扣除已用区间"的保守边距少切 1 片。
由于三组的锚点段互不相同，这个顺序不改变首段与中能量组的窗口位置。

【定位】参数调整测试，不推荐作为正式推理方法。100 首摇滚自建集上 Top-1 49.14%
（低于 v2 的 49.86% 与 v2.1a 的 50.00%），正式推理仍推荐 predict_v2。

用法：
    python -m src.ml.predict_v21b --audio song.mp3 --dry-run
    python -m src.ml.predict_v21b --audio song.mp3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from src.common.config import Config, load_config
from src.ml.predict_v2 import GROUP_SPECS
from src.ml.predict_v21a import (
    _predict,
    _print_plan,
    fmt,
    plan_pooled,
    plan_single,
    select_groups_v21a,
)


def plan_groups_b(groups: list[dict], segments: list[dict], seg_seconds: float) -> list[dict]:
    """高能量组（单窗口，与 v2 同口径）→ 首段 → 中能量组（同簇跨段）。"""
    first = GROUP_SPECS[2][0]
    hi = GROUP_SPECS[0][0]
    rank = {hi: 0, first: 1}
    order = sorted(range(len(groups)), key=lambda i: (rank.get(groups[i]["name"], 2), i))

    plans: dict[int, dict] = {}
    used: list[tuple[float, float]] = []
    for i in order:
        g = groups[i]
        name = g["name"]
        if name == hi:
            plan = (plan_single(g, seg_seconds, used)
                    or plan_pooled(g, segments, seg_seconds, used))
        elif name == first:
            # 首段恒为第 0 段，与高能量/中能量锚点不同段，不会重叠：
            # 用无占用分支（= v2 的 plan_window），保持 9 s / 3 片的原口径。
            plan = plan_single(g, seg_seconds, None)
        else:
            plan = (plan_pooled(g, segments, seg_seconds, used)
                    or plan_single(g, seg_seconds, used))
        if plan is None:
            continue
        plans[i] = plan
        used.extend((p["start"], p["end"]) for p in plan["parts"])
    return [plans[i] for i in range(len(groups)) if i in plans]


def predict_v21b(cfg: Config, audio: Path, bundle: dict, topk: int = 3,
                 dry_run: bool = False, structure: dict | None = None) -> dict:
    """v2.1b：仅中能量组同簇跨段，高能量组保留连续单窗口。"""
    return _predict(cfg, audio, bundle, topk=topk, dry_run=dry_run,
                    structure=structure, plan_fn=plan_groups_b)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M4-v2.1b：中能量组同簇跨段 + 加权融合推理")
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
        r = predict_v21b(cfg, audio, {"labels": [], "dim": 0, "kind": "handcrafted"},
                         topk=args.topk, dry_run=True)
        _print_plan(r, "v2.1b：仅中能量组同簇跨段，3 秒切片")
        return 0

    import joblib

    models_dir = cfg.path("runs") / "models"
    model_path = Path(args.model_path) if args.model_path else models_dir / "handcrafted_fma_svm.joblib"
    if not model_path.exists():
        sys.exit(f"找不到模型 {model_path}，请先运行 train-baseline 或指定 --model-path")

    bundle = joblib.load(model_path)
    t0 = time.perf_counter()
    try:
        r = predict_v21b(cfg, audio, bundle, topk=args.topk)
    except ValueError as exc:
        sys.exit(str(exc))

    print(f"文件     {audio}")
    print(f"模型     {model_path.name}")
    print(f"       （特征 {bundle['kind']} / 数据集 {bundle['dataset']} / {bundle['model_name']}）")
    _print_plan(r, "v2.1b：仅中能量组同簇跨段，3 秒切片")
    print("预测结果：")
    for rank, i in enumerate(r["order"], 1):
        print(f"  {rank}. {r['labels'][i]:<14s} {fmt(r['scores'][i])}")
    print(f"耗时     {time.perf_counter() - t0:.2f}s")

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
