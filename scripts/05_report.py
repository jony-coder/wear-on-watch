"""Scores, statistics and figures -> results/<tag>/summary.md"""
import _path
import argparse
import json
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from wearwatch.data import LABELS, PLACEMENTS, RATES, Wear, unwindow
from wearwatch.mcu import WATCH
from wearwatch.metrics import confusion, f1, paired_bootstrap, person_scores

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 160, "savefig.bbox": "tight"})

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/wear")
p.add_argument("--quick", action="store_true")
a = p.parse_args()
data = Wear(a.data)
runs = _path.ROOT / "runs" / (data.tag + ("_quick" if a.quick else ""))
out = _path.ROOT / "results" / runs.name
settings = json.loads((runs / "settings.json").read_text())
warn = "SYNTHETIC DATA - NOT A RESULT" if data.fake else ("QUICK TEST - NOT A RESULT" if a.quick else "")

# ---- scores: one confusion matrix per person and model
cms = {}
for d in sorted(x for x in runs.iterdir() if x.is_dir()):
    files = sorted(d.glob("fold_*.pkl"))
    if len(files) != settings["folds"]:
        raise SystemExit(f"{d.name}: {len(files)} of {settings['folds']} folds. Finish 03_run.py first.")
    for f in files:
        r = pickle.loads(f.read_bytes())
        for kind, preds in (("float", r["pred"]), ("int8", r["pred_int8"])):
            for s, pr in preds.items():
                y = data.truth[s]
                cms.setdefault((d.name, kind), {})[s] = confusion(y, unwindow(pr.astype(np.int64), len(y)))
people = sorted(next(iter(cms.values())))
score = {k: np.array([person_scores(v)[s] for s in people]) for k, v in cms.items()}
pooled = {k: f1(sum(v.values())) for k, v in cms.items()}
watch = pd.read_csv(out / "watch.csv").set_index("name")


def diff(x, y):
    m, lo, hi = paired_bootstrap(score[x], score[y])
    return f"{100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]" + ("" if lo <= 0 <= hi else " *")


def row(name):
    w = watch.loc[name]
    return {"Model (int8)": name, "Macro-F1": f"{100 * score[name, 'int8'].mean():.1f}",
            "Worst person": f"{100 * score[name, 'int8'].min():.1f}",
            "Flash kB": f"{w.flash / 1024:.1f}", "RAM kB": f"{w.ram / 1024:.1f}",
            "M instr.": f"{w.instructions / 1e6:.2f}", "ms at 64 MHz (at least)": f"{w.min_ms:.0f}"}


sensing = []
for pl in PLACEMENTS:
    for rate in RATES:
        n = f"{pl}_{rate}hz"
        sensing.append(row(n) | {"Raw data B/s": len(PLACEMENTS[pl]) * rate * 2,
                                 "Change vs all4_50hz": "-" if n == "all4_50hz" else diff((n, "int8"), ("all4_50hz", "int8"))})
comp, control, quant = [], [], []
for pl in ("all4", "wrist"):
    b = f"{pl}_50hz"
    comp.append(row(b) | {"Change vs full size": "-"})
    for pct in (50, 75):
        comp.append(row(f"{b}_prune{pct}") | {"Change vs full size": diff((f"{b}_prune{pct}", "int8"), (b, "int8"))})
        control.append({"Size": f"{b}, {pct}% of filters removed",
                        "Pruned": f"{100 * score[f'{b}_prune{pct}', 'int8'].mean():.1f}",
                        "Trained small": f"{100 * score[f'{b}_small{pct}', 'int8'].mean():.1f}",
                        "Pruned - small": diff((f"{b}_prune{pct}", "int8"), (f"{b}_small{pct}", "int8"))})
for n in watch.index:
    quant.append({"Model": n, "float32": f"{100 * score[n, 'float'].mean():.1f}",
                  "int8": f"{100 * score[n, 'int8'].mean():.1f}", "int8 - float32": diff((n, "int8"), (n, "float"))})

activity = pd.DataFrame({"Activity": LABELS} | {
    n: 100 * pooled[n, "int8"] for n in ("all4_50hz", "wrist_50hz", "wrist_10hz", "wrist_50hz_prune75")})
activity["wrist - all4"] = activity["wrist_50hz"] - activity["all4_50hz"]
activity["pruned - full (wrist)"] = activity["wrist_50hz_prune75"] - activity["wrist_50hz"]
activity = activity.sort_values("wrist - all4")


# ---- figures
def finish(fig, name):
    if warn:
        fig.text(0.5, 0.5, warn, ha="center", va="center", rotation=20, fontsize=22, color="#ec4647", alpha=0.45)
    fig.savefig(out / name)
    plt.close(fig)


fig, ax = plt.subplots(figsize=(6.4, 3.6))
for n in watch.index:
    if n.split("_")[0] not in ("all4", "wrist") or "_50hz" not in n:
        continue
    pl = n.split("_")[0]
    small = "small" in n
    c = BLUE if pl == "all4" else ORANGE
    ax.scatter(watch.loc[n].min_ms, 100 * score[n, "int8"].mean(), s=60, zorder=3, linewidth=1.8,
               facecolor="white" if small else c, edgecolor=c)
for pl, c in (("all4", BLUE), ("wrist", ORANGE)):
    line = [f"{pl}_50hz", f"{pl}_50hz_prune50", f"{pl}_50hz_prune75"]
    ax.plot(watch.loc[line].min_ms, [100 * score[n, "int8"].mean() for n in line], color=c, lw=2, zorder=2)
    ax.annotate("four watches" if pl == "all4" else "right wrist only",
                (watch.loc[line[0]].min_ms, 100 * score[line[0], "int8"].mean()),
                xytext=(0, 10 if pl == "all4" else -18), textcoords="offset points", ha="right", color=INK)
ax.scatter([], [], s=60, color=MUTED, label="full, then pruned 50 / 75 %")
ax.scatter([], [], s=60, facecolor="white", edgecolor=MUTED, linewidth=1.8, label="trained small from scratch")
ax.legend(frameon=False, loc="lower right", fontsize=9)
ax.set(xlabel="Compute per window on the watch, ms (lower bound, 64 MHz Cortex-M4)", ylabel="Macro-F1, % (mean over people)")
ax.grid(color=GRID, lw=0.8, zorder=0)
ax.margins(y=0.2)
finish(fig, "compression.png")

fig, ax = plt.subplots(figsize=(6.4, 5.4))
order = activity.sort_values("wrist - all4", ascending=False)
yy = np.arange(len(order))
ax.hlines(yy, order["wrist_50hz"], order["all4_50hz"], color="#bbbbbb", lw=2, zorder=1)
ax.scatter(order["all4_50hz"], yy, color=BLUE, s=48, zorder=3, label="four watches")
ax.scatter(order["wrist_50hz"], yy, color=ORANGE, s=48, zorder=3, label="right wrist only")
ax.set_yticks(yy, order["Activity"], color=INK)
ax.set(xlabel="F1, % (int8, 50 Hz, all people pooled)", xlim=(0, 102))
ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
finish(fig, "activities.png")

# ---- text
md = [f"# Results ({runs.name})\n"]
if warn:
    md.append(f"> **{warn}.** These numbers only show that the pipeline runs.\n")
md.append(f"{len(people)} people, {settings['folds']} people-disjoint folds, {settings['epochs']} epochs, one seed. "
          "Macro-F1 over 19 classes (18 activities + null), computed per person and then averaged. "
          "Changes are in F1 points with a paired-bootstrap 95% interval over people; `*` means the interval "
          "excludes 0 (not corrected for the number of comparisons).\n")
ref = ("deepconvlstm_all4_50hz", "float")
full = ("all4_50hz", "float")
line = f"Starting point: WatchNet float32, four watches: {100 * score[full].mean():.1f} per person, {100 * np.nanmean(pooled[full]):.1f} pooled."
if ref in score:
    line += (f" DeepConvLSTM trained the same way: {100 * score[ref].mean():.1f} per person, "
             f"{100 * np.nanmean(pooled[ref]):.1f} pooled (WatchNet - DeepConvLSTM: {diff(full, ref)}).")
md.append(line + "\n")
table = lambda rows: pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True) + "\n"
md += [f"Watch: {WATCH['name']}, {WATCH['mhz']} MHz, {WATCH['flash'] // 1024} kB flash, {WATCH['ram'] // 1024} kB RAM "
       "(shared with the firmware). Milliseconds assume one instruction per clock cycle, so real times are longer.\n",
       "## 1. How much sensing is needed?\n", table(sensing),
       "## 2. How small can the model be?\n", table(comp), "![](compression.png)\n",
       "## 3. Control: is pruning better than just training a small model?\n", table(control),
       "## 4. Does int8 cost accuracy?\n", table(quant),
       "## 5. Which activities pay for it?\n",
       activity.to_markdown(index=False, floatfmt=".1f") + "\n", "![](activities.png)\n"]
(out / "summary.md").write_text("\n".join(md))
activity.to_csv(out / "activities.csv", index=False)
pd.DataFrame({f"{n}|{k}": v for (n, k), v in score.items()}, index=pd.Index(people, name="person")).to_csv(out / "people.csv")
print((out / "summary.md").read_text())
print("Written to", out)
