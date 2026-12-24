"""What if a watch is worn upside down, or two watches are swapped? Uses the trained models, no retraining.

1. Recordings: does undoing a mounting mistake make one person's score jump? (finds suspicious recordings)
2. Robustness: what does the same mistake do to everybody else?"""
import _path
import argparse
import pickle
import numpy as np
import pandas as pd
from wearwatch import compress
from wearwatch.data import PLACEMENTS, SENSORS, Wear, reduce, unwindow
from wearwatch.metrics import confusion, f1

CH = {s: slice(3 * i, 3 * i + 3) for i, s in enumerate(SENSORS)}


def upside_down(w, sensor):
    """Watch turned 180 degrees on the limb: x and y change sign, z (out of the display) does not."""
    w = w.copy()
    w[:, :, CH[sensor]] *= np.array([-1, -1, 1], np.float32)
    return w


def swap(w, a, b):
    out = w.copy()
    out[:, :, CH[a]], out[:, :, CH[b]] = w[:, :, CH[b]], w[:, :, CH[a]]
    return out


CHANGES = {"as recorded": lambda w: w}
CHANGES |= {f"{s} upside down": (lambda w, s=s: upside_down(w, s)) for s in SENSORS}
CHANGES["arms swapped"] = lambda w: swap(w, "right_arm", "left_arm")
CHANGES["legs swapped"] = lambda w: swap(w, "right_leg", "left_leg")


def score(res, win, truth, s):
    q = res["q"]
    pred = compress.int8_predict(q, reduce(win, res["placement"], res["rate"]))
    return 100 * float(np.nanmean(f1(confusion(truth, unwindow(pred, len(truth))))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/wear")
    data = Wear(p.parse_args().data)
    runs = _path.ROOT / "runs" / data.tag
    out = _path.ROOT / "results" / data.tag
    md = ["# Mounting mistakes\n", "Macro-F1 (%, int8) per person. Every column applies one change to the recording.\n"]
    for name in ("all4_50hz", "wrist_50hz"):
        rows = {}
        for f in sorted((runs / name).glob("fold_*.pkl")):
            res = pickle.loads(f.read_bytes())
            used = {SENSORS[c // 3] for c in PLACEMENTS[res["placement"]]}
            for s in res["test"]:
                rows[s] = {k: score(res, c(data.win[s]), data.truth[s], s) for k, c in CHANGES.items()
                           if k == "as recorded" or any(u in k for u in used) or ("swapped" in k and (len(used) == 4 or "arms" in k))}
                print(name, s, {k: round(v, 1) for k, v in rows[s].items()}, flush=True)
        t = pd.DataFrame(rows).T.sort_index()
        t.index.name = "person"
        t.loc["mean"] = t.mean()
        md += [f"## {name}\n", t.to_markdown(floatfmt=".1f") + "\n"]
    (out / "mounting.md").write_text("\n".join(md))
    print("Written to", out / "mounting.md")
