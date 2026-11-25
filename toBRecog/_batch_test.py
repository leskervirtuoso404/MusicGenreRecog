"""批量测试脚本：对 toBRecog/mp3 下所有音频调用两个识别工具的核心函数。

用法： python toBRecog/_batch_test.py

输出：
    终端紧凑表格
    toBRecog/result/summary.json                 全部歌曲的汇总结果
    toBRecog/result/<歌曲名>/tempo_key.json      BPM 与调式
    toBRecog/result/<歌曲名>/structure.json      段落切分结果
    toBRecog/result/<歌曲名>/structure.png       段落切分图
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path("audio_toolkit").resolve()))
from detect_tempo_key import analyze as tempo_analyze  # noqa: E402
from segment_structure import analyze as seg_analyze  # noqa: E402

MP3_DIR = Path("toBRecog/mp3")
OUT_DIR = Path("toBRecog/result")

files = sorted(MP3_DIR.glob("*.mp3"))
print(f"共 {len(files)} 个文件\n")
print("name\tdur\tbpm\tbpm_raw\tshift\tstab\tcv\tkey\tmargin\tconf\t"
      "segs\tclusters\tseq\tcost_s")


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


results = []
for f in files:
    song_dir = OUT_DIR / f.stem
    song_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tk = tempo_analyze(f, 22050, 512, 0.0, 3)
    sg = seg_analyze(f, 22050, 512, 8, 8.0, 6, 64, 0.0,
                     str(song_dir / "structure.png"), False)
    cost = time.time() - t0

    dump(song_dir / "tempo_key.json", tk)
    dump(song_dir / "structure.json", sg)

    t, k = tk["tempo"], tk["key"]
    print("\t".join(str(x) for x in [
        f.name, tk["duration"], t["bpm"], t["bpm_raw"], t["octave_shift"],
        t["stability"], t["beat_interval_cv"], k["key"], k["margin"],
        k["confidence"], sg["n_segments"], sg["n_clusters"], sg["sequence"],
        f"{cost:.1f}",
    ]))
    results.append({"file": f.name, "dir": str(song_dir), "cost_s": round(cost, 1),
                    "tempo_key": tk, "structure": sg})

OUT_DIR.mkdir(parents=True, exist_ok=True)
dump(OUT_DIR / "summary.json", results)
print(f"\n已写入 {OUT_DIR / 'summary.json'}（每首歌的明细在同名子文件夹）")
