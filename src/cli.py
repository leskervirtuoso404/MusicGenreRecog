"""统一 CLI 入口。

    python -m src.cli <子命令> [参数]

子命令会随里程碑推进逐步补齐。
"""

from __future__ import annotations

import argparse
import sys

from src.common import cache, manifest
from src.ml import baseline, embedding, predict, predict_v2, transfer


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="src.cli", description="音乐流派识别工程 CLI")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-manifest", help="扫描 GTZAN + FMA medium 生成统一清单")
    p.add_argument("--config", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--no-probe", action="store_true")
    p.set_defaults(func=manifest.main)

    p = sub.add_parser("cache-features", help="批量提取并缓存路线 A 的切片特征")
    p.add_argument("--config", default=None)
    p.add_argument("--manifest", default=None)
    p.add_argument("--kind", default="handcrafted", choices=cache.KINDS)
    p.add_argument("--jobs", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cache.main)

    p = sub.add_parser("train-baseline", help="路线 A：手工特征 + SVM/GBDT 训练与评估")
    p.add_argument("--config", default=None)
    p.add_argument("--manifest", default=None)
    p.add_argument("--dataset", default="both", choices=("fma", "gtzan", "both"))
    p.add_argument("--model", default="both", choices=("svm", "hgb", "logreg", "mlp", "both"))
    p.add_argument("--kind", default="handcrafted")
    p.set_defaults(func=baseline.main)

    p = sub.add_parser("cache-embeddings", help="路线 C：批量提取预训练模型 embedding")
    p.add_argument("--config", default=None)
    p.add_argument("--manifest", default=None)
    p.add_argument("--backbone", default="mert95", choices=sorted(embedding.BACKBONES))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default=None, help="推理设备，如 cuda:0 / cpu；默认自动选择（有 GPU 就用 GPU）")
    p.add_argument("--layers", default="last",
                   help='多层融合：last（默认）/ mean / 层号如 "6-12"、"6,9,12"（拼接）')
    p.add_argument("--shard-index", type=int, default=0, help="分片序号（多进程并发时用，0-based）")
    p.add_argument("--num-shards", type=int, default=1, help="分片总数（>1 时按行号取模拆分，多个进程各跑一份）")
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=embedding.main)

    p = sub.add_parser("predict", help="M4：给单个音频文件输出流派 Top-k 预测")
    p.add_argument("--audio", default=None)
    p.add_argument("--model-path", default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--list-models", action="store_true")
    p.set_defaults(func=predict.main)

    p = sub.add_parser("predict-v2", help="M4-v2：结构感知多段采样 + 加权融合推理")
    p.add_argument("--audio", default=None)
    p.add_argument("--model-path", default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--json", default=None)
    p.add_argument("--dry-run", action="store_true", help="只输出采样计划，不加载模型")
    p.set_defaults(func=predict_v2.main)

    p = sub.add_parser("transfer", help="M4：跨数据集迁移实验（hiphop/pop/rock 三共有类）")
    p.add_argument("--config", default=None)
    p.add_argument("--manifest", default=None)
    p.add_argument("--kind", default="handcrafted")
    p.add_argument("--model", default="svm", choices=("svm", "hgb", "logreg"))
    p.add_argument("--direction", default="fma2gtzan", choices=("fma2gtzan", "gtzan2fma"))
    p.set_defaults(func=transfer.main)

    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    args = ap.parse_args(argv)
    # 子命令自己的参数由各自的解析器负责，这里去掉开头的子命令名
    return args.func(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
