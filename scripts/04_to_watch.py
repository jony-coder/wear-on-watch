"""Compile each int8 model for the watch's Cortex-M4, run it in an emulator, and check every logit."""
import _path
import argparse
import json
import pickle
import numpy as np
import pandas as pd
from wearwatch import compress, mcu
from wearwatch.data import Wear
from wearwatch.model import cost

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/wear")
p.add_argument("--quick", action="store_true")
p.add_argument("--windows", type=int, default=200, help="windows checked on this computer")
p.add_argument("--m4-windows", type=int, default=5, help="windows checked in the (slow) emulator")
a = p.parse_args()
data = Wear(a.data)
runs = _path.ROOT / "runs" / (data.tag + ("_quick" if a.quick else ""))
rows = []
for d in sorted(x for x in runs.iterdir() if x.is_dir()):
    res = pickle.loads((d / "fold_0.pkl").read_bytes())
    if "q" not in res:
        continue
    raw, _ = data.stack(res["test"], res["placement"], res["rate"])
    raw = raw[np.linspace(0, len(raw) - 1, a.windows).astype(int)]
    ref = compress.int8_logits(res["q"], raw)
    build = mcu.write_header(res["q"], res["samples"], _path.ROOT / "build" / d.name)
    same_pc = np.array_equal(ref, mcu.run_on_host(build, raw))
    pick = np.linspace(0, len(raw) - 1, a.m4_windows).astype(int)
    out, instr, flash, ram = mcu.run_on_m4(mcu.compile_m4(build), raw[pick])
    ram += raw[0].nbytes                              # the float window the sensor driver fills
    same_m4 = np.array_equal(ref[pick], out)
    if not (same_pc and same_m4):
        raise SystemExit(f"{d.name}: C and Python disagree (PC {same_pc}, M4 {same_m4})")
    c = cost(res["in_ch"], res["channels"], res["samples"])
    rows.append(dict(name=d.name, macs=c["macs"], flash=flash, ram=ram, instructions=instr,
                     min_ms=instr / (mcu.WATCH["mhz"] * 1e3)))
    r = rows[-1]
    print(f"{d.name:22s} flash {flash / 1024:5.1f} kB  RAM {ram / 1024:4.1f} kB  "
          f"{instr / 1e6:5.2f} M instructions  at least {r['min_ms']:5.1f} ms  identical logits: yes")
res_dir = _path.ROOT / "results" / runs.name
res_dir.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(res_dir / "watch.csv", index=False)
(res_dir / "watch.json").write_text(json.dumps(mcu.WATCH))
print("Next: python scripts/05_report.py")
