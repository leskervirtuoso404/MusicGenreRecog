"""临时批量测试脚本（测试完成后删除）：对 toBRecog/mp3 下所有音频调用三个工具的核心函数。

用法： python toBRecog/_batch_test.py
输出： 终端紧凑表格 + toBRecog/_results/summary.json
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
OUT_DIR = Path("toBRecog/_results")

files = sorted(MP3_DIR.glob("*.mp3"))
print(f"共 {len(files)} 个文件\n")
print("name\tdur\tbpm\tbpm_raw\tshift\tstab\tcv\tkey\tmargin\tconf\t"
      "segs\tclusters\tseq\tcost_s")

results = []
for f in files:
    t0 = time.time()
    tk = tempo_analyze(f, 22050, 512, 0.0, 3)
    sg = seg_analyze(f, 22050, 512, 8, 8.0, 6, 64, 0.0, None, False)
    cost = time.time() - t0

    t, k = tk["tempo"], tk["key"]
    print("\t".join(str(x) for x in [
        f.name, tk["duration"], t["bpm"], t["bpm_raw"], t["octave_shift"],
        t["stability"], t["beat_interval_cv"], k["key"], k["margin"],
        k["confidence"], sg["n_segments"], sg["n_clusters"], sg["sequence"],
        f"{cost:.1f}",
    ]))
    results.append({"file": f.name, "cost_s": round(cost, 1),
                    "tempo_key": tk, "structure": sg})

OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "summary.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n已写入 {OUT_DIR / 'summary.json'}")
