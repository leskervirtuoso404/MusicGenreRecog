"""路线 C：预训练音频模型 embedding + 轻量分类头。

backbone 用 transformers 的预训练音频模型，把每首曲子的 3 秒切片过一遍网络，
取最后一层隐状态的时序均值作为该切片的 embedding，再落盘成 .npy（按 uid 命名，
可断点续跑）。分类头沿用 baseline.py 的切片级训练 -> 曲目级聚合流程，
只需 `train-baseline --kind embed_<backbone> --model logreg` 即可复用。

用法：
    python -m src.cli cache-embeddings --backbone mert95
    python -m src.cli train-baseline --kind embed_mert95 --model logreg
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.audio import load
from src.common.config import PROJECT_ROOT, Config, load_config

# backbone 注册表：repo / 采样率 / 是否需要远程代码
# local 为可选的本地权重目录（相对项目根），存在时优先使用，避免重复下载
BACKBONES: dict[str, dict] = {
    "mert95": {"repo": "m-a-p/MERT-v1-95M", "sr": 24000, "trust_remote_code": True,
               "local": "models/MERT-v1-95M"},
    "mert330": {"repo": "m-a-p/MERT-v1-330M", "sr": 24000, "trust_remote_code": True,
                "local": "models/MERT-v1-330M"},
    "ast": {"repo": "MIT/ast-finetuned-audioset-10-10-0.4593", "sr": 16000,
            "trust_remote_code": False, "local": "models/AST-audioset"},
}


def resolve_repo(spec: dict) -> str:
    """本地权重目录存在就用本地，否则回落到 HuggingFace 仓库名。"""
    local = spec.get("local")
    if local:
        path = PROJECT_ROOT / local
        if path.exists():
            return str(path)
    return spec["repo"]


def kind_of(backbone: str, layers: str = "last") -> str:
    """缓存目录名。layers != 'last' 时带后缀，避免与单层缓存混用。"""
    if layers == "last":
        return f"embed_{backbone}"
    tag = layers.strip().replace(",", "-").replace(" ", "")
    return f"embed_{backbone}_L{tag}"


def parse_kind(kind: str) -> tuple[str | None, str]:
    """从 kind 反解 (backbone, layers)；非 embed_ 前缀返回 (None, 'last')。"""
    if not kind.startswith("embed_"):
        return None, "last"
    rest = kind[len("embed_"):]
    for b in sorted(BACKBONES, key=len, reverse=True):
        if rest == b:
            return b, "last"
        if rest.startswith(b + "_L"):
            return b, rest[len(b) + 2:]
    return rest, "last"


def _layer_indices(spec: str, n_layers: int) -> list[int]:
    """把 layers 规格解析成 hidden_states 下标。

    hidden_states 长度 = n_layers+1：0 是输入嵌入层，1..n_layers 是各 Transformer 层。
    支持 last（默认）/ all / "6-12" / "6,9,12"（数字即层号）。
    """
    spec = spec.strip().lower()
    if spec in ("", "last"):
        return [n_layers]
    if spec == "all":
        return list(range(1, n_layers + 1))
    idxs: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            idxs.extend(range(int(a), int(b) + 1))
        elif part:
            idxs.append(int(part))
    picked = [i for i in idxs if 1 <= i <= n_layers]
    return picked or [n_layers]


def segment_audio(y: np.ndarray, sr: int, seg_seconds: float) -> list[np.ndarray]:
    """非重叠切片；不足一个切片的余量丢弃（与手工特征口径一致）。"""
    n = int(round(seg_seconds * sr))
    if n <= 0 or y.shape[0] < n:
        return []
    n_seg = y.shape[0] // n
    return [y[i * n:(i + 1) * n] for i in range(n_seg)]


class Embedder:
    """把 3 秒音频切片批量编码成定长向量。"""

    def __init__(self, backbone: str, device: str | None = None, layers: str = "last"):
        import torch
        import transformers

        if backbone not in BACKBONES:
            raise ValueError(f"未知 backbone: {backbone}，可选 {sorted(BACKBONES)}")
        spec = BACKBONES[backbone]
        self.name = backbone
        self.repo = resolve_repo(spec)
        self.sr: int = spec["sr"]
        self.layers = layers

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        trust = spec["trust_remote_code"]
        self.extractor = transformers.AutoFeatureExtractor.from_pretrained(
            self.repo, trust_remote_code=trust
        )
        self.model = transformers.AutoModel.from_pretrained(
            self.repo, trust_remote_code=trust
        ).to(self.device).eval()
        self.dim = int(self.model.config.hidden_size)

    def _multi_layer_embed(self, inputs: dict, spec: str):
        """用 forward hook 抓取各 Transformer 层输出后融合。

        部分 backbone（如 transformers 5.x 下的 MERT）即使传 output_hidden_states
        也拿不到 hidden_states，因此直接从 encoder 各层 hook 输出，稳得多。
        """
        import torch

        enc = getattr(self.model, "encoder", None)
        if enc is None:
            inner = getattr(self.model, "model", None)
            enc = getattr(inner, "encoder", None)
        layers = getattr(enc, "layers", None) or getattr(enc, "layer", None)
        if not layers:
            out = self.model(**inputs)
            return out.last_hidden_state.mean(dim=1)

        n = len(layers)
        idxs = list(range(1, n + 1)) if spec == "mean" else _layer_indices(spec, n)
        store: dict[int, "torch.Tensor"] = {}

        def mk(i):
            def fn(module, args, output):
                t = output[0] if isinstance(output, (tuple, list)) else output
                store[i] = t
            return fn

        handles = [layers[i - 1].register_forward_hook(mk(i)) for i in idxs]
        try:
            self.model(**inputs)
        finally:
            for h in handles:
                h.remove()

        vecs = [store[i].mean(dim=1) for i in idxs if i in store]
        if spec == "mean":
            return torch.stack(vecs, dim=0).mean(dim=0)
        return vecs[0] if len(vecs) == 1 else torch.cat(vecs, dim=1)

    def embed(self, segments: list[np.ndarray]) -> np.ndarray:
        """输入若干等长切片，返回 (n_segment, out_dim) 的 float32 embedding。

        layers=last：只用最后一层时序均值（与原行为一致）；
        layers=mean：对除输入层外的各层时序均值再平均；
        layers="6-12" / "6,9,12"：取这些层，拼接各自的时序均值。
        """
        import torch

        inputs = self.extractor(
            [s.astype(np.float32) for s in segments],
            sampling_rate=self.sr,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items() if k != "attention_mask"}

        spec = self.layers.strip().lower()
        with torch.no_grad():
            if spec in ("", "last"):
                out = self.model(**inputs)
                hidden = getattr(out, "last_hidden_state", None)
                if hidden is None:
                    hidden = out.pooler_output.unsqueeze(1)
                emb = hidden.mean(dim=1)
            else:
                emb = self._multi_layer_embed(inputs, spec)
        return emb.detach().cpu().numpy().astype(np.float32)

    def embed_file(self, path: Path, max_seconds: float, seg_seconds: float) -> np.ndarray | None:
        y = load(path, sr=self.sr, max_seconds=max_seconds)
        if y is None:
            return None
        segs = segment_audio(y, self.sr, seg_seconds)
        if not segs:
            return None
        return self.embed(segs)


def cache_embeddings(
    cfg: Config,
    df: pd.DataFrame,
    backbone: str,
    batch_size: int = 16,
    limit: int | None = None,
    device: str | None = None,
    layers: str = "last",
    shard_index: int = 0,
    num_shards: int = 1,
) -> pd.DataFrame:
    """逐曲提取 embedding 并落盘；已存在的文件直接跳过。

    num_shards > 1 时只处理本分片（按行号取模），以便起多个进程并发喂 GPU：
    单进程时 CPU 解码与 GPU 推理严格串行，GPU 大量空转；多进程分片可让
    "一个进程在解码、另一个在用 GPU"错峰重叠。各分片写不同 uid，互不冲突。

    layers 控制多层融合（见 Embedder.embed）；不同取值写不同目录，互不覆盖。
    """
    emb = Embedder(backbone, device=device, layers=layers)
    out_dir = cfg.path("runs") / "features" / kind_of(backbone, layers)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[embedding] backbone={emb.repo}  sr={emb.sr}  dim={emb.dim}  layers={layers}  "
          f"device={emb.device}  shard={shard_index}/{num_shards}", flush=True)

    rows = df[df["readable"]].copy()
    if num_shards > 1:
        rows = rows.iloc[shard_index::num_shards].copy()
    if limit:
        rows = rows.head(limit)

    max_seconds = cfg["audio.clip_seconds"]
    seg_seconds = cfg["audio.segment_seconds"]

    buf_seg: list[np.ndarray] = []
    buf_uid: list[str] = []
    pending: dict[str, list[np.ndarray]] = {}
    out_paths: dict[str, Path] = {}
    complete: set[str] = set()
    failures: list[dict] = []

    def flush() -> None:
        while len(buf_seg) >= batch_size:
            chunk_seg = buf_seg[:batch_size]
            chunk_uid = buf_uid[:batch_size]
            del buf_seg[:batch_size]
            del buf_uid[:batch_size]
            vecs = emb.embed(chunk_seg)
            for uid, v in zip(chunk_uid, vecs):
                pending[uid].append(v)
            save_ready()

    def save_ready() -> None:
        busy = set(buf_uid)
        for uid in [u for u in complete if u not in busy]:
            arr = np.stack(pending.pop(uid))
            path = out_paths.pop(uid)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, arr)
            complete.discard(uid)

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None

    it = rows.iterrows()
    desc = f"[embedding] {backbone}" + (f" #{shard_index}" if num_shards > 1 else "")
    if tqdm:
        it = tqdm(it, total=len(rows), desc=desc, ncols=90)

    for _, r in it:
        uid = str(r["uid"])
        out_path = out_dir / str(r["dataset"]) / f"{uid}.npy"
        if out_path.exists():
            continue

        y = load(cfg.root / r["path"], sr=emb.sr, max_seconds=max_seconds)
        if y is None:
            failures.append({"uid": uid, "error": "解码失败"})
            continue
        segs = segment_audio(y, emb.sr, seg_seconds)
        if not segs:
            failures.append({"uid": uid, "error": "音频过短，无法切出切片"})
            continue

        pending[uid] = []
        out_paths[uid] = out_path
        buf_seg.extend(segs)
        buf_uid.extend([uid] * len(segs))
        complete.add(uid)
        flush()

    if buf_seg:
        vecs = emb.embed(buf_seg)
        for uid, v in zip(buf_uid, vecs):
            pending[uid].append(v)
        buf_seg.clear()
        buf_uid.clear()
    save_ready()

    fail_df = pd.DataFrame(failures, columns=["uid", "error"])
    fail_tag = f"_shard{shard_index}" if num_shards > 1 else ""
    fail_df.to_csv(out_dir / f"_failed{fail_tag}.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"[embedding] {backbone}{fail_tag}: 处理 {len(rows)} 首，失败 {len(failures)} 首 -> {out_dir}")
    return fail_df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="路线 C：批量提取预训练模型 embedding 并缓存")
    ap.add_argument("--config", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--backbone", default="mert95", choices=sorted(BACKBONES))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default=None, help="推理设备，如 cuda:0 / cpu；默认自动选择（有 GPU 就用 GPU）")
    ap.add_argument("--layers", default="last",
                    help='多层融合：last（默认）/ mean（各层时序均值再平均）/ 层号如 "6-12" 或 "6,9,12"（拼接）')
    ap.add_argument("--shard-index", type=int, default=0, help="分片序号（多进程并发时用，0-based）")
    ap.add_argument("--num-shards", type=int, default=1, help="分片总数（>1 时按行号取模拆分，多个进程各跑一份）")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 首（调试用）")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    manifest = Path(args.manifest).resolve() if args.manifest else (cfg.path("runs") / "manifest.csv")
    if not manifest.exists():
        sys.exit(f"找不到清单 {manifest}，请先运行 build-manifest")

    if not 0 <= args.shard_index < args.num_shards:
        sys.exit(f"--shard-index 必须在 [0, {args.num_shards}) 内")

    df = pd.read_csv(manifest)
    cache_embeddings(
        cfg, df, args.backbone, batch_size=args.batch_size, limit=args.limit,
        device=args.device, layers=args.layers,
        shard_index=args.shard_index, num_shards=args.num_shards,
    )
    return 0
