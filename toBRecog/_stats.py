"""统计脚本：对 toBRecog/result/summary.json 做汇总统计。

用法： python toBRecog/_stats.py
"""

from __future__ import annotations

import json
import statistics as st
from collections import Counter
from pathlib import Path

import numpy as np

rows = json.loads(Path("toBRecog/result/summary.json").read_text(encoding="utf-8"))

print("=" * 78)
print("一、BPM")
bpms = [r["tempo_key"]["tempo"]["bpm"] for r in rows]
print(f"min/median/max/mean = {min(bpms)} / {st.median(bpms)} / {max(bpms)} / {np.mean(bpms):.1f}")
buckets = Counter("(0,90)" if b < 90 else "[90,120)" if b < 120
                  else "[120,150)" if b < 150 else "[150,+)"
                  for b in bpms)
print("分档：", dict(sorted(buckets.items())))
print("octave_shift 全部为 0：", all(r["tempo_key"]["tempo"]["octave_shift"] == 0 for r in rows))

print("=" * 78)
print("二、速度稳定性")
stabs = [r["tempo_key"]["tempo"]["stability"] for r in rows]
cvs = [r["tempo_key"]["tempo"]["beat_interval_cv"] for r in rows]
print(f"stability min/median/max = {min(stabs)} / {st.median(stabs)} / {max(stabs)}")
print(f"beat_interval_cv min/median/max = {min(cvs):.4f} / {st.median(cvs):.4f} / {max(cvs):.4f}")
print(f"corr(stability, cv) = {np.corrcoef(stabs, cvs)[0, 1]:.3f}")

print("=" * 78)
print("三、调式")
keys = [r["tempo_key"]["key"]["key"] for r in rows]
print("全部调式：", keys)
print("大调/小调：", Counter("major" if k.endswith("major") else "minor" for k in keys))
print("主音分布：", dict(Counter(k.split()[0] for k in keys)))
print("置信度：", dict(Counter(r["tempo_key"]["key"]["confidence"] for r in rows)))
margins = [r["tempo_key"]["key"]["margin"] for r in rows]
print(f"margin min/median/max = {min(margins)} / {st.median(margins)} / {max(margins)}")
tunings = [r["tempo_key"]["key"]["tuning_offset"] for r in rows]
print(f"tuning_offset 绝对值 max = {max(abs(t) for t in tunings)}")

print("=" * 78)
print("四、结构")
durs = [r["tempo_key"]["duration"] for r in rows]
segs = [r["structure"]["n_segments"] for r in rows]
print(f"段落数 min/median/max/mean = {min(segs)} / {st.median(segs)} / {max(segs)} / {np.mean(segs):.1f}")
print(f"平均段长 = {np.mean([d / s for d, s in zip(durs, segs)]):.1f}s")
print(f"corr(时长, 段落数) = {np.corrcoef(durs, segs)[0, 1]:.3f}")
print("聚类数：", dict(Counter(r["structure"]["n_clusters"] for r in rows)))

roles = Counter()
for r in rows:
    for s in r["structure"]["segments"]:
        roles[s["role"]] += 1
print("全部段落的功能标签分布：", dict(roles.most_common()))
print("平均每类出现次数：", {k: round(v / len(rows), 1) for k, v in roles.most_common()})

print("=" * 78)
print("五、逐曲结构（类别序列 / 段落数 / 最长段）")
for r in rows:
    s = r["structure"]
    longest = max(s["segments"], key=lambda x: x["duration"])
    print(f"{r['file'][:34]:<34} {s['n_segments']:>2}段 "
          f"最长 {longest['duration']:>5.1f}s({longest['role']})  {s['sequence']}")

print("=" * 78)
print("六、耗时")
costs = [r["cost_s"] for r in rows]
print(f"单曲（BPM+调式+结构）耗时 s: min {min(costs)} / median {st.median(costs)} / max {max(costs)}")
print(f"总耗时 {sum(costs):.1f}s；排除首曲预热后 mean {np.mean(costs[1:]):.1f}s")
