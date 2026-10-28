"""M4：命令行推理 —— 给一个音频文件，输出流派 Top-k 预测。

模型来自 `train-baseline` 保存的 runs/models/*.joblib（含特征来源、标签列表等信息），
因此推理时的特征提取方式与训练完全一致：
  - kind=handcrafted  : librosa 手工特征（切片级 mean/std）
  - kind=embed_<backbone>: 预训练模型 embedding

用法：
    python -m src.cli predict --audio song.mp3
    python -m src.cli predict --audio song.mp3 --model-path runs/models/embed_mert95_fma_logreg.joblib
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from src.common.audio import load
from src.common.config import Config, load_config
from src.common.features import segment_features


def featurize(cfg: Config, audio: Path, kind: str, backbone: str | None,
              layers: str = "last") -> np.ndarray | None:
    """把整首音频切成若干 3 秒切片并提特征，返回 (n_segment, dim)；失败返回 None。"""
    if kind == "handcrafted":
        y = load(audio, sr=cfg["audio.sample_rate"], max_seconds=cfg["audio.clip_seconds"])
        if y is None:
            return None
        return segment_features(y, cfg["audio.sample_rate"], cfg)

    from src.ml.embedding import Embedder

    emb = Embedder(backbone, layers=layers)
    return emb.embed_file(
        audio,
        max_seconds=cfg["audio.clip_seconds"],
        seg_seconds=cfg["audio.segment_seconds"],
    )


def predict_scores(bundle: dict, X: np.ndarray) -> np.ndarray:
    """返回曲目级的 (n_class,) 概率：先取切片概率，再按切片平均。"""
    model = bundle["model"]
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
    else:
        from src.common.metrics import softmax

        proba = softmax(model.decision_function(X))
    return proba.mean(axis=0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M4：命令行流派推理")
    ap.add_argument("--audio", default=None, help="待识别音频文件路径")
    ap.add_argument("--model-path", default=None,
                    help="默认 runs/models/handcrafted_fma_svm.joblib")
    ap.add_argument("--config", default=None)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--list-models", action="store_true", help="列出可用模型后退出")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    models_dir = cfg.path("runs") / "models"

    if args.list_models:
        files = sorted(models_dir.glob("*.joblib")) if models_dir.exists() else []
        if not files:
            print("还没有已保存的模型，请先运行 train-baseline")
        for f in files:
            print(" ", f.relative_to(cfg.root))
        return 0

    if not args.audio:
        sys.exit("需要 --audio 指定音频文件，或加 --list-models 查看可用模型")

    import joblib

    model_path = Path(args.model_path) if args.model_path else models_dir / "handcrafted_fma_svm.joblib"
    if not model_path.exists():
        sys.exit(f"找不到模型 {model_path}，请先运行 train-baseline 或指定 --model-path")

    bundle = joblib.load(model_path)
    audio = Path(args.audio)
    if not audio.exists():
        sys.exit(f"找不到音频文件 {audio}")

    X = featurize(cfg, audio, bundle["kind"], bundle.get("backbone"), bundle.get("layers", "last"))
    if X is None or X.shape[0] == 0:
        sys.exit(f"无法解码或音频过短: {audio}（至少需要 {cfg['audio.segment_seconds']} 秒）")

    labels = list(bundle["labels"])
    if X.shape[1] != bundle["dim"]:
        sys.exit(f"特征维度不匹配：模型期望 {bundle['dim']}，实际 {X.shape[1]}")

    scores = predict_scores(bundle, X)
    order = np.argsort(scores)[::-1][: max(1, args.topk)]

    print(f"文件     {audio}")
    print(f"模型     {model_path.name}")
    print(f"       （特征 {bundle['kind']} / 数据集 {bundle['dataset']} / {bundle['model_name']}）")
    print(f"切片数   {X.shape[0]}")
    print("预测结果：")
    for rank, i in enumerate(order, 1):
        print(f"  {rank}. {labels[i]:<14s} {scores[i] * 100:6.2f}%")
    return 0
