"""M4-v2：结构感知的多段采样推理。

与 predict.py 的唯一区别是"取哪些切片"：

    v1：前 30 秒 -> 10 个连续 3 秒切片 -> 概率等权平均
    v2：先做结构分析，按"高能量段 / 中能量段 / 首段"三段取样
        （15 / 12 / 9 秒，5 / 4 / 3 片，共 36 秒 12 片）
        -> 段内均值 -> 置信度修正 -> 归一化加权 -> 融合

模型、特征定义、切片长度（3 秒）全部保持不变，因此不需要重新训练；
若结构分析不可用（音频过短、只切出 1 段等），自动回退成 v1 的前 30 秒口径。

用法：
    python -m src.cli predict-v2 --audio song.mp3
    python -m src.cli predict-v2 --audio song.mp3 --json out.json
    python -m src.cli predict-v2 --audio song.mp3 --dry-run   # 只看采样计划，不加载模型
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from src.common.audio import load
from src.common.config import PROJECT_ROOT, Config, load_config
from src.common.features import frame_features

# 三段采样配比：(名称, 目标时长秒, 最多切片数, 基础权重)
GROUP_SPECS = (
    ("高能量段", 15.0, 5, 0.45),
    ("中能量段", 12.0, 4, 0.35),
    ("首段", 9.0, 3, 0.20),
)
MARGIN = 1.5        # 段内取窗时避开两端的秒数（段落边界最不可靠）
MIN_GROUP = 6.0     # 段内可用长度不足该值时丢弃该组
CONF_LOW = 0.7      # 置信度系数的下界
STRUCT_SR = 22050   # 结构分析采样率，与 audio_toolkit 的工具保持一致

# 进程级 Embedder 缓存：批量推理时避免每首歌重复加载 MERT 权重
_EMBEDDER_CACHE: dict[tuple[str, str], object] = {}


def get_embedder(backbone: str, layers: str):
    key = (backbone, layers)
    if key not in _EMBEDDER_CACHE:
        from src.ml.embedding import Embedder

        _EMBEDDER_CACHE[key] = Embedder(backbone, layers=layers)
    return _EMBEDDER_CACHE[key]


# ---------------------------------------------------------------- 结构分析

def analyze_structure(path: Path) -> dict:
    """调用 audio_toolkit 的结构识别工具（只取段落边界与能量，不读 role）。"""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from audio_toolkit.segment_structure import analyze

    return analyze(
        path, sr=STRUCT_SR, hop=512, agg=8, min_segment=8.0,
        n_clusters=6, kernel_size=64, max_seconds=0.0,
    )


def _weighted_median(values: list[float], weights: list[float]) -> float:
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    order = np.argsort(v)
    v, w = v[order], w[order]
    c = np.cumsum(w)
    if c[-1] <= 0:
        return float(np.median(v))
    return float(v[int(np.searchsorted(c, 0.5 * c[-1]))])


def select_groups(segments: list[dict]) -> list[dict]:
    """按能量与位置挑出三组代表段；同一段不会重复入选。

    高能量段：rms_db 最高且时长 >= 8 s 的段
    中能量段：rms_db 最接近全曲（按段落时长加权）中位数的其余段
    首段    ：第 1 段
    """
    song_db = _weighted_median(
        [s["rms_db"] for s in segments], [s["duration"] for s in segments]
    )
    eligible = [i for i, s in enumerate(segments) if s["duration"] >= 8.0]
    pool = eligible or list(range(len(segments)))

    hi = max(pool, key=lambda i: segments[i]["rms_db"])
    rest = [i for i in range(len(segments)) if i != hi]
    mid = min(rest, key=lambda i: abs(segments[i]["rms_db"] - song_db)) if rest else None

    picks: list[tuple[int, tuple]] = [(hi, GROUP_SPECS[0])]
    if mid is not None:
        picks.append((mid, GROUP_SPECS[1]))
    if 0 not in (hi, mid):
        picks.append((0, GROUP_SPECS[2]))

    return [
        {"name": name, "seg_index": idx, "seg": segments[idx],
         "need": need, "max_slices": n, "weight": w}
        for idx, (name, need, n, w) in picks
    ]


def plan_window(group: dict, seg_seconds: float) -> dict | None:
    """在段内居中开窗，返回实际窗口与切片数。

    优先避开两端 MARGIN 秒（段落边界最不可靠）；若段太短、避让会白白切掉切片，
    就取消边距，保证"段够长时能取满 5/4/3 片"。
    """
    seg = group["seg"]
    dur = seg["end"] - seg["start"]
    margin = MARGIN if dur >= group["need"] + 2 * MARGIN else 0.0

    lo, hi = seg["start"] + margin, seg["end"] - margin
    if hi - lo < MIN_GROUP:
        return None

    length = min(group["need"], hi - lo)
    center = 0.5 * (seg["start"] + seg["end"])
    start = max(lo, min(center - 0.5 * length, hi - length))

    n = min(group["max_slices"], int(np.floor((hi - start) / seg_seconds + 1e-6)))
    if n <= 0:
        return None

    return {
        "name": group["name"],
        "seg_index": group["seg_index"],
        "seg_start": seg["start"],
        "seg_end": seg["end"],
        "seg_duration": seg["duration"],
        "rms_db": seg["rms_db"],
        "start": round(start, 2),
        "end": round(start + n * seg_seconds, 2),
        "n_slices": n,
        "weight": group["weight"],
    }


def build_spans(plans: list[dict], seg_seconds: float) -> tuple[list[tuple], list[int]]:
    """把各组窗口拆成具体的 3 秒切片区间，并记录每片属于哪一组。"""
    spans: list[tuple[float, float]] = []
    owner: list[int] = []
    for gi, g in enumerate(plans):
        for k in range(g["n_slices"]):
            a = g["start"] + k * seg_seconds
            spans.append((a, a + seg_seconds))
            owner.append(gi)
    return spans, owner


# ---------------------------------------------------------------- 特征

def featurize_handcrafted(cfg: Config, y: np.ndarray, sr: int,
                          spans: list[tuple]) -> np.ndarray | None:
    """逐切片提手工特征，口径与训练时的 segment_features 完全一致。"""
    hop = int(cfg["features.hop_length"])
    per_seg = int(round(float(cfg["audio.segment_seconds"]) * sr / hop))
    need = per_seg * hop

    rows = []
    for a, _ in spans:
        i0 = int(round(a * sr))
        seg = y[i0:i0 + need]
        if seg.size < need:
            return None
        F = frame_features(seg, sr, cfg)[:per_seg]
        rows.append(np.concatenate([F.mean(axis=0), F.std(axis=0)]))
    return np.vstack(rows).astype(np.float32)


def featurize_embedding(cfg: Config, audio: Path, bundle: dict,
                        spans: list[tuple]) -> np.ndarray | None:
    """逐切片提预训练 embedding；切片长度与训练时一致（3 秒）。"""
    emb = get_embedder(bundle["backbone"], bundle.get("layers", "last"))
    y = load(audio, sr=emb.sr, max_seconds=None)
    if y is None:
        return None

    n = int(round(float(cfg["audio.segment_seconds"]) * emb.sr))
    segs = []
    for a, _ in spans:
        i0 = int(round(a * emb.sr))
        seg = y[i0:i0 + n]
        if seg.size < n:
            seg = np.pad(seg, (0, n - seg.size))
        segs.append(seg)
    return emb.embed(segs)


def slice_proba(bundle: dict, X: np.ndarray) -> np.ndarray:
    """切片级类别概率；不支持 predict_proba 时退化为 decision_function + softmax。"""
    model = bundle["model"]
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    from src.common.metrics import softmax

    return softmax(model.decision_function(X))


# ---------------------------------------------------------------- 融合

def fuse(group_probas: list[np.ndarray], weights: list[float]) -> dict:
    """段间加权融合：段内已均值 -> 置信度修正 -> 归一化权重 -> 加权求和。

    置信度 c_g = clip(1 - H(p_g)/log C, CONF_LOW, 1)，
    让"自己都说不准"的段自动降权。
    """
    means = np.stack(group_probas)
    n_class = means.shape[1]
    base = np.asarray(weights, dtype=float)
    base = base / base.sum()

    if n_class <= 1:
        conf = np.ones(len(group_probas))
    else:
        conf = np.array([
            float(np.clip(1.0 - (-(np.clip(p, 1e-12, 1.0) * np.log(np.clip(p, 1e-12, 1.0))).sum())
                          / np.log(n_class), CONF_LOW, 1.0))
            for p in group_probas
        ])

    w = base * conf
    w = w / w.sum()
    final = w @ means

    winner = int(np.argmax(final))
    tops = [int(np.argmax(p)) for p in group_probas]
    agreement = float(sum(wi for wi, t in zip(w, tops) if t == winner))

    return {"scores": final, "raw_weights": base, "conf": conf, "weights": w,
            "group_scores": means, "group_top": tops, "agreement": agreement}


# ---------------------------------------------------------------- 主流程

def predict_v2(cfg: Config, audio: Path, bundle: dict, topk: int = 3,
               dry_run: bool = False, structure: dict | None = None) -> dict:
    """structure: 可选，批量推理时传入已算好的结构分析结果以复用（省掉重复的 3-5 秒）。"""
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
        groups = select_groups(st["segments"])
        if len(groups) < 2:
            raise ValueError("可用代表段少于 2 个")
        plans = [p for p in (plan_window(g, seg_seconds) for g in groups) if p]
        if len(plans) < 2:
            raise ValueError("不足 2 个段能取出有效窗口")
        total_w = sum(p["weight"] for p in plans)   # 合并被丢弃的组后重新归一
        for p in plans:
            p["weight"] = round(p["weight"] / total_w, 3)
        info["plans"] = plans
    except Exception as exc:
        info["fallback"] = True
        info["fallback_reason"] = f"{type(exc).__name__}: {exc}"
        plans = []

    if dry_run:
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
                          "n_slices": int(X.shape[0]), "weight": 1.0}]
    else:
        spans, owner = build_spans(plans, seg_seconds)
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
            "n_slices": int(X.shape[0]), **fused,
            "order": [int(i) for i in order],
            "elapsed": round(time.perf_counter() - t0, 2)}


def fmt(value: float) -> str:
    return f"{value * 100:6.2f}%"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M4-v2：结构感知多段采样 + 加权融合推理")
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
        r = predict_v2(cfg, audio, {"labels": [], "dim": 0, "kind": "handcrafted"},
                       topk=args.topk, dry_run=True)
        _print_plan(r, dry_run=True)
        return 0

    import joblib

    models_dir = cfg.path("runs") / "models"
    model_path = Path(args.model_path) if args.model_path else models_dir / "handcrafted_fma_svm.joblib"
    if not model_path.exists():
        sys.exit(f"找不到模型 {model_path}，请先运行 train-baseline 或指定 --model-path")

    bundle = joblib.load(model_path)
    try:
        r = predict_v2(cfg, audio, bundle, topk=args.topk)
    except ValueError as exc:
        sys.exit(str(exc))

    print(f"文件     {audio}")
    print(f"模型     {model_path.name}")
    print(f"       （特征 {bundle['kind']} / 数据集 {bundle['dataset']} / {bundle['model_name']}）")
    _print_plan(r, dry_run=False)

    print("预测结果：")
    for rank, i in enumerate(r["order"], 1):
        print(f"  {rank}. {r['labels'][i]:<14s} {fmt(r['scores'][i])}")
    print(f"耗时     {r['elapsed']:.2f}s")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "file": r["file"],
            "fallback": r["fallback"],
            "fallback_reason": r["fallback_reason"],
            "n_segments": r["n_segments"],
            "sequence": r["sequence"],
            "plans": r["plans"],
            "weights": [float(x) for x in r["weights"]],
            "conf": [float(x) for x in r["conf"]],
            "agreement": r["agreement"],
            "group_top": [r["labels"][i] if r["labels"] else i for i in r["group_top"]],
            "group_scores": r["group_scores"].tolist(),
            "scores": {lab: float(s) for lab, s in zip(r["labels"], r["scores"])},
            "topk": [{"label": r["labels"][i], "score": float(r["scores"][i])}
                     for i in r["order"]],
            "elapsed": r["elapsed"],
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"结果已写入 {out}")

    return 0


def _print_plan(r: dict, dry_run: bool) -> None:
    if r["fallback"]:
        print(f"结构    不可用 -> 回退 v1（{r['fallback_reason']}）")
    else:
        print(f"结构    {r['n_segments']} 段   序列 {r['sequence']}")
    print("采样计划（v2：结构感知，3 秒切片）")
    head = f"{'#':>2}  {'组':<10}{'段':>4}  {'窗口':<15}{'时长':>6}  {'能量':>7}{'切片':>5}{'权重':>7}"
    if not dry_run:
        head += f"{'置信度':>9}{'归一权重':>11}  {'段内Top1':>16}"
    print(head)
    print("-" * (74 if dry_run else 114))

    for i, p in enumerate(r["plans"], 1):
        window = f"{p['start']:7.1f}-{p['end']:<7.1f}"
        line = (f"{i:>2}  {p['name']:<10}{p.get('seg_index', '-'):>4}  {window:<15}"
                f"{p['end'] - p['start']:>5.1f}s  {p.get('rms_db', float('nan')):>6.1f}"
                f"{p['n_slices']:>5}{p['weight']:>7.2f}")
        if not dry_run:
            top = r["labels"][r["group_top"][i - 1]]
            score = r["group_scores"][i - 1][r["group_top"][i - 1]]
            line += f"{r['conf'][i - 1]:>9.3f}{r['weights'][i - 1]:>11.3f}  "
            line += f"{top + ' ' + fmt(score).strip():>16}"
        print(line)
    print("-" * (74 if dry_run else 114))
    if not dry_run:
        print(f"切片总数 {r['n_slices']}    段间一致性 {r['agreement']:.3f}")


if __name__ == "__main__":
    sys.exit(main())
