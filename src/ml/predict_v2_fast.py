"""M4-v2-fast：与 predict_v2 同口径的加速版推理（只改"怎么算"，不改"怎么切"）。

## 慢在哪里（v2 单首 ~5.9 s，CPU 只用 1 核、GPU 几乎空转）

1. **同一首歌被反复整曲解码**：
   结构分析 1 次（22 050 Hz）＋ 手工特征 1 次（22 050 Hz）＋ 每个 embedding
   模型各 1 次（24 000 Hz）。7 个模型里 3 个走 embedding，共 5～6 次全曲解码。
2. **特征被重复计算**：7 个模型共用 3 份特征（4 个手工模型完全同一份 102 维；
   2 个 MERT 末层模型完全同一份 768 维），v2 却按模型各算一遍。
3. **单线程 + 串行**：librosa 的 chroma_cens / recurrence_matrix / 层次聚类
   基本只用 1 个核（CPU < 20% 就是这么来的）；批量循环是一个 for 串行跑 100 首。
4. **GPU 只亮几十毫秒**：一首歌 embedding 只有 12 个 3 秒切片，前向计算量极小，
   其余时间 GPU 都在等 CPU 解码与提特征。

## 这里的做法（切法与融合完全不动，可与 predict_v2 逐项对照）

A. 每首歌**只解码一次**（soundfile 读原生采样率），再用与 `load()` 同一条
   soxr 路径重采样到 22 050 / 24 000，数值与 `load(sr=...)` 一致；
B. 结构分析直接吃已解码的波形（`segment_structure.analyze(y=...)`），
   省掉第二次整曲解码；
C. **按特征规格去重**：4 个手工模型共用一份 X；mert95 末层与 mert95 L6-12
   用「一次 forward + hook 并集」同时产出，等价于两次独立 forward；
D. 批量侧可选**多进程**（`--workers`）：每首的解码 / 结构分析 / 提特征在多核上
   并行，GPU 前向与其他进程的 CPU 解码自然错峰。

## 一致性

选段（select_groups / plan_window）、切片（build_spans）、特征口径
（featurize_handcrafted / Embedder）、融合（fuse）全部复用 predict_v2，
只有"解码次数"和"特征复用"变了，因此 top-1、分数、采样计划应与
predict_v2 保持一致（浮点误差量级）。

用法：
    python -m src.ml.predict_v2_fast --audio song.mp3
    python -m src.ml.predict_v2_fast --audio a.mp3 b.mp3 c.mp3 --workers 4 --json out.json
    python -m src.ml.predict_v2_fast --models runs/models/embed_mert95_fma_logreg.joblib --audio song.mp3

注意：--workers>1 只在「多首歌」时才有收益（单首歌内部的结构分析是串行依赖）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.common.audio import _resample
from src.common.config import Config, load_config
from src.ml.predict_v2 import (
    STRUCT_SR,
    build_spans,
    fuse,
    get_embedder,
    plan_window,
    select_groups,
    slice_proba,
)

# 与 run_eval 相同的 7 个评测模型（存在即用；--models 可覆盖）
DEFAULT_MODEL_FILES = (
    "embed_mert95_gtzan_logreg.joblib",
    "handcrafted_gtzan_svm.joblib",
    "handcrafted_gtzan_hgb.joblib",
    "embed_mert95_L6-12_fma_logreg.joblib",
    "embed_mert95_fma_logreg.joblib",
    "handcrafted_fma_svm.joblib",
    "handcrafted_fma_hgb.joblib",
)


# ---------------------------------------------------------------- 解码

def _read_native(path: Path) -> tuple[np.ndarray, int]:
    """整曲解码一次：原生采样率、单声道、float32（与 load() 的前半段相同）。"""
    import soundfile as sf

    with sf.SoundFile(str(path)) as f:
        native_sr = f.samplerate
        data = f.read(dtype="float32", always_2d=True)
    if data.size == 0:
        raise ValueError(f"音频为空: {path}")
    y = data.mean(axis=1)   # 立体声 -> 单声道
    return np.ascontiguousarray(y, dtype=np.float32), int(native_sr)


def _analyze_y(y: np.ndarray) -> dict:
    """结构分析与 predict_v2.analyze_structure 同一套参数，只是复用已解码波形。"""
    if str(Path(__file__).resolve().parents[2]) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from audio_toolkit.segment_structure import analyze

    return analyze(None, sr=STRUCT_SR, hop=512, agg=8, min_segment=8.0,
                   n_clusters=6, kernel_size=64, max_seconds=0.0, y=y)


# ---------------------------------------------------------------- 特征规格

def spec_of(bundle: dict) -> tuple:
    """模型需要哪种特征：('handcrafted', None, None) 或 ('embed', backbone, layers)。"""
    if bundle["kind"] == "handcrafted":
        return ("handcrafted", None, None)
    return ("embed", bundle["backbone"], str(bundle.get("layers", "last")))


def _slices_from(y: np.ndarray, sr: int, spans: list[tuple], seg_seconds: float) -> list[np.ndarray]:
    """按 spans 从已解码波形上切 3 秒片段；末尾不足时补零（与 v2 一致）。"""
    n = int(round(seg_seconds * sr))
    segs = []
    for a, _ in spans:
        i0 = int(round(a * sr))
        seg = y[i0:i0 + n]
        if seg.size < n:
            seg = np.pad(seg, (0, n - seg.size))
        segs.append(seg)
    return segs


def embed_multi(emb, segments: list[np.ndarray], specs: list[str]) -> dict[str, np.ndarray]:
    """一次 forward 同时产出多个 layers 规格的 embedding。

    与分别调用 Embedder.embed(layers=spec) 等价：hook 抓住所需层的全部输出
    （并集），再按各规格的层号做「均值 + 拼接」。
    """
    import torch

    from src.ml.embedding import _layer_indices

    inputs = emb.extractor(
        [s.astype(np.float32) for s in segments],
        sampling_rate=emb.sr, return_tensors="pt", padding=True,
    )
    inputs = {k: v.to(emb.device) for k, v in inputs.items() if k != "attention_mask"}

    enc = getattr(emb.model, "encoder", None)
    if enc is None:
        inner = getattr(emb.model, "model", None)
        enc = getattr(inner, "encoder", None)
    layers = getattr(enc, "layers", None) or getattr(enc, "layer", None)
    if not layers:
        return {s: emb.embed(segments) for s in specs}

    n = len(layers)
    idx_map = {}
    for s in specs:
        key = s.strip().lower()
        idx_map[s] = list(range(1, n + 1)) if key == "mean" else _layer_indices(key, n)
    union = sorted({i for idxs in idx_map.values() for i in idxs})

    store: dict[int, "torch.Tensor"] = {}

    def mk(i):
        def fn(module, args, output):
            t = output[0] if isinstance(output, (tuple, list)) else output
            store[i] = t
        return fn

    handles = [layers[i - 1].register_forward_hook(mk(i)) for i in union]
    try:
        with torch.no_grad():
            emb.model(**inputs)
    finally:
        for h in handles:
            h.remove()

    out: dict[str, np.ndarray] = {}
    for s, idxs in idx_map.items():
        vecs = [store[i].mean(dim=1) for i in idxs if i in store]
        if not vecs:
            raise RuntimeError(f"未能取到 layers={s} 的输出")
        if s.strip().lower() == "mean":
            t = torch.stack(vecs, dim=0).mean(dim=0)
        else:
            t = vecs[0] if len(vecs) == 1 else torch.cat(vecs, dim=1)
        out[s] = t.detach().cpu().numpy().astype(np.float32)
    return out


# ---------------------------------------------------------------- 主流程

def predict_v2_fast(cfg: Config, audio: Path, bundles: list[dict], topk: int = 3,
                    structure: dict | None = None) -> list[dict]:
    """对一首歌跑完若干模型；返回与 bundles 一一对应的结果列表。

    加速点在函数内部：整曲只解码一次、结构分析复用波形、同规格特征只算一次、
    多个 layers 规格共用一次 forward。切法与融合仍走 predict_v2 的实现。
    """
    t_all = time.perf_counter()
    seg_seconds = float(cfg["audio.segment_seconds"])
    sr22 = int(cfg["audio.sample_rate"])
    clip = float(cfg["audio.clip_seconds"])
    specs = [spec_of(b) for b in bundles]
    from src.ml.embedding import BACKBONES

    emb_srs = sorted({BACKBONES[bb]["sr"] for kind, bb, _ in specs if kind == "embed"})

    timings: dict[str, float] = {}

    # ① 解码一次，再按需重采样（与 load(sr=...) 同一条 soxr 路径）
    t = time.perf_counter()
    raw, native = _read_native(audio)
    timings["decode"] = time.perf_counter() - t

    t = time.perf_counter()
    y22 = _resample(raw, native, sr22)
    timings["resample_22k"] = time.perf_counter() - t

    y_emb: dict[int, np.ndarray] = {}
    for s in emb_srs:
        t = time.perf_counter()
        y_emb[s] = _resample(raw, native, s)
        timings[f"resample_{s // 1000}k"] = time.perf_counter() - t
    del raw

    # ② 结构分析（复用 y22），选段与开窗沿用 predict_v2
    plans: list[dict] = []
    err: str | None = None
    t = time.perf_counter()
    try:
        st = structure or _analyze_y(y22)
        groups = select_groups(st["segments"])
        if len(groups) < 2:
            raise ValueError("可用代表段少于 2 个")
        plans = [p for p in (plan_window(g, seg_seconds) for g in groups) if p]
        if len(plans) < 2:
            raise ValueError("不足 2 个段能取出有效窗口")
        total_w = sum(p["weight"] for p in plans)
        for p in plans:
            p["weight"] = round(p["weight"] / total_w, 3)
    except Exception as exc:
        plans = []
        err = f"{type(exc).__name__}: {exc}"
    timings["structure"] = time.perf_counter() - t

    base_info = {
        "file": str(audio), "fallback": err is not None, "fallback_reason": err,
        "plans": plans, "n_positions": len(plans),
        "n_segments": st["n_segments"] if err is None else None,
        "sequence": st["sequence"] if err is None else None,
        "duration": st["duration"] if err is None else None,
    }

    # ③ 按"特征规格"去重后提特征
    X_by_spec: dict[tuple, np.ndarray] = {}
    owner: list[int] = []
    weights: list[float] = []

    if err is None:
        spans, owner = build_spans(plans, seg_seconds)
        weights = [p["weight"] for p in plans]

        if ("handcrafted", None, None) in specs:
            from src.ml.predict_v2 import featurize_handcrafted

            t = time.perf_counter()
            X = featurize_handcrafted(cfg, y22, sr22, spans)
            timings["feat_handcrafted"] = time.perf_counter() - t
            if X is None:
                raise ValueError(f"切片特征提取失败: {audio}")
            X_by_spec[("handcrafted", None, None)] = X

        backbones: dict[str, list[str]] = {}
        for kind, backbone, layers in specs:
            if kind == "embed":
                backbones.setdefault(backbone, [])
                if layers not in backbones[backbone]:
                    backbones[backbone].append(layers)
        for backbone, layer_specs in backbones.items():
            emb = get_embedder(backbone, "last")
            segs = _slices_from(y_emb[emb.sr], emb.sr, spans, seg_seconds)
            t = time.perf_counter()
            vecs = embed_multi(emb, segs, layer_specs)
            timings[f"feat_embed_{backbone}"] = time.perf_counter() - t
            for layers in layer_specs:
                X_by_spec[("embed", backbone, layers)] = vecs[layers]
    else:
        # 结构不可用 -> 与 v2 相同：回退 v1 的"前 30 秒"口径
        from src.common.features import segment_features
        from src.ml.embedding import segment_audio

        timings["feat_handcrafted"] = 0.0
        if ("handcrafted", None, None) in specs:
            t = time.perf_counter()
            X_by_spec[("handcrafted", None, None)] = segment_features(
                y22[: int(clip * sr22)], sr22, cfg)
            timings["feat_handcrafted"] = time.perf_counter() - t

        backbones = {}
        for kind, backbone, layers in specs:
            if kind == "embed":
                backbones.setdefault(backbone, [])
                if layers not in backbones[backbone]:
                    backbones[backbone].append(layers)
        for backbone, layer_specs in backbones.items():
            emb = get_embedder(backbone, "last")
            segs = segment_audio(y_emb[emb.sr][: int(clip * emb.sr)], emb.sr, seg_seconds)
            if not segs:
                raise ValueError(f"音频过短，无法切出切片: {audio}")
            t = time.perf_counter()
            vecs = embed_multi(emb, segs, layer_specs)
            timings[f"feat_embed_{backbone}"] = time.perf_counter() - t
            for layers in layer_specs:
                X_by_spec[("embed", backbone, layers)] = vecs[layers]

    # ④ 逐模型打分 + 融合（与 v2 完全相同的调用）
    results: list[dict] = []
    for bundle, spec in zip(bundles, specs):
        X = X_by_spec[spec]
        labels = list(bundle.get("labels") or [])
        info = dict(base_info)
        if err is not None:
            owner = [0] * X.shape[0]
            weights = [1.0]
            info["plans"] = [{"name": "回退前30秒", "start": 0.0,
                              "end": round(X.shape[0] * seg_seconds, 2),
                              "n_slices": int(X.shape[0]), "weight": 1.0}]
            info["n_positions"] = 1
        if X is None or X.shape[0] != len(owner):
            raise ValueError(f"切片特征提取失败: {audio}")
        if X.shape[1] != bundle["dim"]:
            raise ValueError(f"特征维度不匹配：模型期望 {bundle['dim']}，实际 {X.shape[1]}")

        proba = slice_proba(bundle, X)
        group_probas = [proba[[i for i, o in enumerate(owner) if o == gi]].mean(axis=0)
                        for gi in range(len(weights))]
        fused = fuse(group_probas, weights)
        order = np.argsort(fused["scores"])[::-1][: max(1, topk)]

        results.append({
            **info, "labels": labels, "X_rows": int(X.shape[0]),
            "n_slices": int(X.shape[0]), **fused,
            "order": [int(i) for i in order],
            "timings": {k: round(v, 3) for k, v in timings.items()},
            "elapsed": round(time.perf_counter() - t_all, 2),
        })
    return results


def predict_v2_fast_one(cfg: Config, audio: Path, bundle: dict, topk: int = 3,
                        structure: dict | None = None) -> dict:
    """单模型接口：便于与 predict_v2 一对一替换/对照。"""
    return predict_v2_fast(cfg, audio, [bundle], topk=topk, structure=structure)[0]


# ---------------------------------------------------------------- 批量 / 多进程

_WORKER: dict = {}


def _init_worker(config_path: str | None, model_paths: list[str]) -> None:
    import joblib

    # 每个 worker 自己把 torch 的 CPU 线程压到 1：进程级并行已经吃满多核，
    # 再让 OpenMP 在每个进程里开 16 个自旋线程只会互相抢核。
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass
    _WORKER["cfg"] = load_config(config_path)
    _WORKER["bundles"] = [joblib.load(p) for p in model_paths]


def _worker_task(args: tuple[str, int]) -> tuple[str, list[dict] | None, str | None]:
    path, topk = args
    try:
        res = predict_v2_fast(_WORKER["cfg"], Path(path), _WORKER["bundles"], topk=topk)
        return path, res, None
    except Exception as exc:
        return path, None, f"{type(exc).__name__}: {exc}"


def predict_many(config_path: str | None, model_paths: list[str], files: list[Path],
                 workers: int = 1, topk: int = 3) -> list[tuple[str, list[dict] | None, str | None]]:
    """批量推理；workers>1 时每首歌一个进程任务，模型在每个 worker 里只加载一次。"""
    tasks = [(str(f), topk) for f in files]
    if workers <= 1:
        _init_worker(config_path, model_paths)
        return [_worker_task(t) for t in tasks]

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(config_path, model_paths)) as ex:
        return list(ex.map(_worker_task, tasks))


# ---------------------------------------------------------------- CLI

def _resolve_models(arg: str | None) -> list[str]:
    if arg:
        paths = [p for p in arg.split(",") if p.strip()]
    else:
        models_dir = Path("runs") / "models"
        paths = [str(models_dir / n) for n in DEFAULT_MODEL_FILES if (models_dir / n).exists()]
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        raise SystemExit(f"找不到模型文件：{', '.join(missing)}")
    return paths


def _resolve_audio(patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    for pat in patterns:
        p = Path(pat)
        if p.is_dir():
            files.extend(sorted(p.glob("*.mp3")))
        elif any(ch in pat for ch in "*?"):
            files.extend(sorted(Path().glob(pat)))
        else:
            files.append(p)
    return [f for f in files if f.exists()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M4-v2-fast：v2 口径的加速推理")
    ap.add_argument("--audio", nargs="+", required=True,
                    help="音频文件 / 目录 / 通配符，可给多个")
    ap.add_argument("--models", default=None,
                    help="逗号分隔的 joblib 路径；默认用 run_eval 的 7 个模型")
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=1,
                    help="多进程数（多首歌才有收益；GPU 上建议 2~4）")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--json", default=None, help="把逐曲逐模型结果写入 JSON")
    ap.add_argument("--repeat", type=int, default=1, help="每首重复跑几次取平均（计时用）")
    args = ap.parse_args(argv)

    files = _resolve_audio(args.audio)
    if not files:
        raise SystemExit("没有可用的音频文件")
    model_paths = _resolve_models(args.models)
    cfg = load_config(args.config)

    payload = []
    t_all = time.perf_counter()
    for _ in range(max(1, args.repeat)):
        rows = predict_many(args.config, model_paths, files, workers=args.workers, topk=args.topk)
        payload = rows

    for path, res, err in payload:
        print(f"\n{Path(path).name}")
        if err:
            print(f"  失败  {err}")
            continue
        for mp, r in zip(model_paths, res):
            top = r["labels"][r["order"][0]] if r["labels"] else "?"
            print(f"  {Path(mp).stem:<38s} {top:<14s} "
                  f"{r['scores'][r['order'][0]] * 100:6.2f}%  "
                  f"切片 {r['n_slices']:>2d}  回退 {'是' if r['fallback'] else '否'}")
        t = res[0]["timings"]
        print("  耗时  " + "  ".join(f"{k}={v:.2f}s" for k, v in t.items())
              + f"  合计={res[0]['elapsed']:.2f}s")

    n = len(files) * max(1, args.repeat)
    sec = time.perf_counter() - t_all
    per_song = sec / max(1, len(files))
    print(f"\n{n} 首 × {len(model_paths)} 模型：总 {sec:.1f}s，单首 {per_song:.3f}s"
          f"（workers={args.workers}）")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)

        def _conv(v):
            if isinstance(v, np.ndarray):
                return v.tolist()
            return v

        out.write_text(json.dumps([
            {"file": p, "error": e,
             "models": ([{"model": Path(mp).stem,
                          "topk": [{"label": r["labels"][i], "score": float(r["scores"][i])}
                                   for i in r["order"]],
                          "n_slices": r["n_slices"], "fallback": r["fallback"],
                          "plans": r["plans"], "timings": r["timings"],
                          "elapsed": r["elapsed"]}
                         for mp, r in zip(model_paths, res)]
                        if res else None)}
            for p, res, e in payload], ensure_ascii=False, indent=2, default=_conv),
            encoding="utf-8")
        print(f"结果已写入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
