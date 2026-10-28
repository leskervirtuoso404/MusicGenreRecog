"""下载 / 校验 / 解压 FMA (Free Music Archive) 数据集。

参考: https://github.com/mdeff/fma

用法（在项目根目录执行）:
    # 下载并解压 medium 子集 + metadata
    python dataset/scripts/download_fma.py --subset medium

    # 只下载，不解压
    python dataset/scripts/download_fma.py --subset medium --no-extract

    # 只校验已下载的压缩包
    python dataset/scripts/download_fma.py --subset medium --verify-only

    # 只解压已下载的压缩包
    python dataset/scripts/download_fma.py --subset medium --extract-only

    # 从 fma_medium 硬链接生成 fma_small（无需下载 small）
    python dataset/scripts/download_fma.py --link-small

默认数据目录为脚本所在目录的上一级（即 dataset/）下的 fma/，与当前工作目录无关。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# 脚本位于 dataset/scripts/ 下
DATASET_ROOT = Path(__file__).resolve().parent.parent

BASE_URL = "https://os.unil.cloud.switch.ch/fma"

# 各子集的压缩包大小与官方 SHA1（见 mdeff/fma README）
ARCHIVES: dict[str, dict[str, str]] = {
    "metadata": {
        "url": f"{BASE_URL}/fma_metadata.zip",
        "sha1": "f0df49ffe5f2a6008d7dc83c6915b31835dfe733",
        "size": "342 MiB",
    },
    "small": {
        "url": f"{BASE_URL}/fma_small.zip",
        "sha1": "ade154f733639d52e35e32f5593efe5be76c6d70",
        "size": "7.2 GiB",
    },
    "medium": {
        "url": f"{BASE_URL}/fma_medium.zip",
        "sha1": "c67b69ea232021025fca9231fc1c7c1a063ab50b",
        "size": "22.2 GiB",
    },
    "large": {
        "url": f"{BASE_URL}/fma_large.zip",
        "sha1": "497109f4dd721066b5ce5e5f250ec604dc78939e",
        "size": "93 GiB",
    },
}

CHUNK = 1 << 20  # 1 MiB


def human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PiB"


def remote_size(url: str) -> int | None:
    """通过 HEAD 请求获取远端文件大小（字节）。"""
    out = subprocess.run(["curl", "-sIL", "--fail", "--max-time", "30", url],
                         capture_output=True, text=True)
    if out.returncode != 0:
        return None
    sizes = [int(m.group(1)) for line in out.stdout.splitlines()
             if (m := re.match(r"content-length:\s*(\d+)", line, re.I))]
    return sizes[-1] if sizes else None


def download(url: str, dest: Path) -> None:
    """用 curl 下载，支持断点续传。"""
    if shutil.which("curl") is None:
        sys.exit("未找到 curl，请先安装 curl 或手动下载: " + url)

    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0
    if existing:
        size = remote_size(url)
        if size is not None and existing == size:
            print(f"[下载] 已完整下载，跳过: {dest.name} ({human(size)})")
            return
        print(f"[下载] 发现已存在文件（{human(existing)}），尝试断点续传 ...")
    else:
        print(f"[下载] {url}")

    cmd = ["curl", "-L", "--fail", "--retry", "5", "--retry-delay", "3",
           "-C", "-", "-o", str(dest), url]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        sys.exit(f"下载失败（curl 退出码 {e.returncode}）。可重新运行本脚本续传。")
    print(f"[下载] 完成: {dest} ({human(dest.stat().st_size)})")


def sha1(path: Path) -> str:
    h = hashlib.sha1()
    total = path.stat().st_size
    done = 0
    step = max(total // 20, CHUNK)  # 大约每 5% 打印一次进度
    next_print = step
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
            done += len(chunk)
            if total and done >= next_print:
                pct = done / total * 100
                print(f"\r[校验] {pct:5.1f}%  {human(done)} / {human(total)}",
                      end="", flush=True)
                next_print += step
    if total:
        print(f"\r[校验] 100.0%  {human(total)} / {human(total)}")
    return h.hexdigest()


def verify(path: Path, expected: str) -> bool:
    if not path.exists():
        print(f"[校验] 文件不存在: {path}")
        return False
    size = path.stat().st_size
    print(f"[校验] {path.name} ({human(size)})")
    t0 = time.time()
    actual = sha1(path)
    ok = actual == expected
    print(f"[校验] SHA1 {actual}  ({time.time() - t0:.1f}s)")
    print("[校验] " + ("通过 OK" if ok else f"失败，期望 {expected}"))
    return ok


def extract(path: Path, out_dir: Path) -> None:
    """解压 zip 到 out_dir（zip 内自带顶层目录名）。可断点续传：已存在且大小一致的文件跳过。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[解压] {path.name} -> {out_dir}")
    t0 = time.time()
    with zipfile.ZipFile(path) as zf:
        members = zf.infolist()
        total = len(members)
        written = skipped = 0
        for i, m in enumerate(members, 1):
            target = out_dir / m.filename
            if m.is_dir():
                zf.extract(m, out_dir)
            elif target.exists() and target.stat().st_size == m.file_size:
                skipped += 1
            else:
                zf.extract(m, out_dir)
                written += 1
            if i % 500 == 0 or i == total:
                pct = i / total * 100
                print(f"\r[解压] {pct:5.1f}%  ({i}/{total} 项，新解压 {written}，跳过 {skipped})",
                      end="", flush=True)
    print(f"\n[解压] 完成，用时 {time.time() - t0:.1f}s")


def link_small(dest: Path) -> None:
    """用硬链接从 fma_medium/ 生成 fma_small/。

    FMA 的子集是嵌套的（small ⊂ medium ⊂ large），fma_small.zip 里的 8000 首与
    fma_medium/ 中同 id 的文件字节完全一致，因此无需再下载 7.2 GiB，直接硬链接即可
    （同一分区，不额外占用磁盘空间）。
    """
    import os

    medium, small = dest / "fma_medium", dest / "fma_small"
    tracks = dest / "fma_metadata" / "tracks.csv"
    for p in (medium, tracks):
        if not p.exists():
            sys.exit(f"缺少 {p}，请先下载 medium 与 metadata。")

    with tracks.open(newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        head = [a + "." + b for a, b in zip(next(r), next(r))]
        next(r)  # 跳过 track_id 行
        i_sub = head.index("set.subset")
        ids = [int(row[0]) for row in r if row[i_sub] == "small"]

    linked = skipped = 0
    for tid in ids:
        rel = Path(f"{tid // 1000:03d}") / f"{tid:06d}.mp3"
        src, dst = medium / rel, small / rel
        if not src.exists():
            sys.exit(f"medium 中缺少 {rel}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            skipped += 1
        else:
            os.link(src, dst)
            linked += 1
    print(f"[链接] fma_small 共 {len(ids)} 首：新建硬链接 {linked}，已存在 {skipped} -> {small}")


def main() -> None:
    ap = argparse.ArgumentParser(description="FMA 数据集下载/校验/解压")
    ap.add_argument("--subset", default="medium", choices=list(ARCHIVES),
                    help="要下载的子集，默认 medium")
    ap.add_argument("--with-metadata", action="store_true", default=True,
                    help="同时下载 fma_metadata.zip（默认开启）")
    ap.add_argument("--no-metadata", dest="with_metadata", action="store_false",
                    help="不下载 metadata")
    ap.add_argument("--dest", default=str(DATASET_ROOT / "fma"),
                    help="数据根目录，默认 <脚本上级目录>/fma")
    ap.add_argument("--no-extract", action="store_true", help="只下载不解压")
    ap.add_argument("--verify-only", action="store_true", help="只校验")
    ap.add_argument("--extract-only", action="store_true", help="只解压")
    ap.add_argument("--link-small", action="store_true",
                    help="从 fma_medium 硬链接生成 fma_small（无需下载 small）")
    args = ap.parse_args()

    dest = Path(args.dest).resolve()

    if args.link_small:
        link_small(dest)
        return

    raw = dest / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    names = [args.subset] + (["metadata"] if args.with_metadata else [])
    # 去重并保持顺序（subset 为 metadata 时不重复）
    names = list(dict.fromkeys(names))

    for name in names:
        info = ARCHIVES[name]
        zpath = raw / f"fma_{name}.zip"

        if not args.verify_only and not args.extract_only:
            print(f"=== {name} ({info['size']}) ===")
            download(info["url"], zpath)

        if not args.extract_only:
            if not verify(zpath, info["sha1"]):
                sys.exit(1)

        if not args.no_extract and not args.verify_only:
            extract(zpath, dest)

    print("\n全部完成。")


if __name__ == "__main__":
    main()
