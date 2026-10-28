"""下载 / 校验 / 解压 GTZAN 音乐流派数据集。

背景：GTZAN 官方源 (http://opihi.cs.uvic.ca/sound/genres.tar.gz) 与 Kaggle 均已不可用
（mirdata 官方说明 "the audio files of the GTZAN dataset are no longer available"），
此处使用 HuggingFace 数据集 marsyas/gtzan 中托管的原始 genres.tar.gz（1.14 GiB）。

数据内容：1000 首 30 秒 22.05kHz 单声道 WAV，10 个流派各 100 首。
标签即目录名：blues / classical / country / disco / hiphop / jazz / metal / pop / reggae / rock。

用法（在项目根目录执行）:
    python dataset/scripts/download_gtzan.py                 # 下载 + 校验 + 解压
    python dataset/scripts/download_gtzan.py --no-extract    # 只下载
    python dataset/scripts/download_gtzan.py --verify-only   # 只校验
    python dataset/scripts/download_gtzan.py --extract-only  # 只解压

默认数据目录为脚本所在目录的上一级（即 dataset/）下的 GTZAN/，与当前工作目录无关。
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

# 脚本位于 dataset/scripts/ 下
DATASET_ROOT = Path(__file__).resolve().parent.parent

# 优先国内可直连的镜像
URLS = [
    "https://hf-mirror.com/datasets/marsyas/gtzan/resolve/main/data/genres.tar.gz",
    "https://huggingface.co/datasets/marsyas/gtzan/resolve/main/data/genres.tar.gz",
]
SIZE = 1226192050
SHA256 = "b28cc067ff6199bd826f5d1a6931458586d64acae7f44b2e882b7a97af057531"
ARCHIVE = "genres.tar.gz"
GENRES = ["blues", "classical", "country", "disco", "hiphop",
          "jazz", "metal", "pop", "reggae", "rock"]
CHUNK = 1 << 20


def human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def download(dest: Path) -> None:
    if shutil.which("curl") is None:
        sys.exit("未找到 curl，请手动下载 genres.tar.gz 后放到: " + str(dest))

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == SIZE:
        print(f"[下载] 已完整下载，跳过: {dest.name} ({human(SIZE)})")
        return

    for url in URLS:
        print(f"[下载] {url}")
        cmd = ["curl", "-L", "--fail", "--retry", "5", "--retry-delay", "3",
               "-C", "-", "-o", str(dest), url]
        if subprocess.run(cmd).returncode == 0:
            print(f"[下载] 完成: {dest} ({human(dest.stat().st_size)})")
            return
        print(f"[下载] 失败，尝试下一个镜像 ...")
    sys.exit("所有镜像均下载失败，可重新运行本脚本续传。")


def verify(path: Path) -> bool:
    if not path.exists():
        print(f"[校验] 文件不存在: {path}")
        return False
    size = path.stat().st_size
    print(f"[校验] {path.name} ({human(size)})")
    if size != SIZE:
        print(f"[校验] 大小不符，期望 {human(SIZE)}")
        return False

    h = hashlib.sha256()
    done, step, nxt = 0, max(SIZE // 20, CHUNK), max(SIZE // 20, CHUNK)
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
            done += len(chunk)
            if done >= nxt:
                print(f"\r[校验] {done / SIZE * 100:5.1f}%  {human(done)}", end="", flush=True)
                nxt += step
    actual = h.hexdigest()
    print(f"\r[校验] SHA256 {actual}")
    ok = actual == SHA256
    print("[校验] " + ("通过 OK" if ok else f"失败，期望 {SHA256}"))
    return ok


def extract(path: Path, out_dir: Path) -> None:
    """tar.gz 内含顶层 genres/ 目录。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[解压] {path.name} -> {out_dir}")
    t0 = time.time()
    with tarfile.open(path, "r:gz") as tf:
        members = tf.getmembers()
        total = len(members)
        for i, m in enumerate(members, 1):
            tf.extract(m, out_dir, filter="data")
            if i % 100 == 0 or i == total:
                print(f"\r[解压] {i / total * 100:5.1f}%  ({i}/{total})", end="", flush=True)
    print(f"\n[解压] 完成，用时 {time.time() - t0:.1f}s")


def remove_macos_junk(root: Path) -> int:
    """该 tar 包在 macOS 上打过包，含 AppleDouble (._*) 与 .DS_Store 元数据垃圾文件，清掉。"""
    junk = [p for p in root.rglob("*")
            if p.is_file() and (p.name.startswith("._") or p.name == ".DS_Store")]
    for p in junk:
        p.unlink()
    if junk:
        print(f"[清理] 删除 macOS 元数据垃圾文件 {len(junk)} 个")
    return len(junk)


def summarize(root: Path) -> None:
    genres_dir = root / "genres"
    if not genres_dir.exists():
        print(f"[检查] 未找到 {genres_dir}")
        return
    print("[检查] 各流派音频数:")
    total = empty = 0
    for g in GENRES:
        wavs = sorted((genres_dir / g).glob("*.wav"))
        total += len(wavs)
        bad = [w.name for w in wavs if w.stat().st_size == 0]
        empty += len(bad)
        flag = f"  (空文件: {bad})" if bad else ""
        print(f"    {g:10s} {len(wavs):4d}{flag}")
    print(f"[检查] 合计 {total} 个 wav，空文件 {empty} 个")


def main() -> None:
    ap = argparse.ArgumentParser(description="GTZAN 数据集下载/校验/解压")
    ap.add_argument("--dest", default=str(DATASET_ROOT / "GTZAN"),
                    help="数据根目录，默认 <脚本上级目录>/GTZAN")
    ap.add_argument("--no-extract", action="store_true", help="只下载不解压")
    ap.add_argument("--verify-only", action="store_true", help="只校验")
    ap.add_argument("--extract-only", action="store_true", help="只解压")
    args = ap.parse_args()

    dest = Path(args.dest).resolve()
    raw = dest / "raw"
    archive = raw / ARCHIVE

    if not args.verify_only and not args.extract_only:
        raw.mkdir(parents=True, exist_ok=True)
        download(archive)

    if not args.extract_only:
        if not verify(archive):
            sys.exit(1)

    if not args.no_extract and not args.verify_only:
        extract(archive, dest)
        remove_macos_junk(dest)

    summarize(dest)
    print("\n全部完成。")


if __name__ == "__main__":
    main()
