"""Look at the data before training: right files, columns, labels, units?"""
import _path
import argparse
import numpy as np
from wearwatch.data import LABELS, RATE, Wear

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/wear")
d = Wear(p.parse_args().data)
print("SYNTHETIC TEST DATA" if d.fake else "WEAR data", "|", len(d.files), "people:", list(d.files))
if len(d.files) != 18:
    print("WARNING: expected 18 people (sbj_0 to sbj_17)")
total = np.zeros(19)
for s, f in d.files.items():
    n = np.bincount(d.truth[s], minlength=19)
    total += n
    v = np.abs(np.concatenate([w[:25].ravel() for w in d.win[s][::20]]))
    print(f"  sbj_{s:<3} {n.sum() / RATE / 60:5.1f} min  null {n[0] / n.sum():4.0%}  "
          f"activities {np.count_nonzero(n[1:]):2d}/18  typical |acc| {np.median(v):.2f}  max {v.max():.1f}   {f}")
print(f"\nTotal {total.sum() / RATE / 3600:.1f} h, {sum(map(len, d.win.values())):,} windows. Minutes per class:")
for name, n in zip(LABELS, total):
    print(f"  {name:32s}{n / RATE / 60:7.1f}")
