"""Write made-up CSVs in the WEAR layout, only to test the pipeline without the real download.

Nothing measured on these files means anything: activities are sine waves plus noise."""
import _path
import numpy as np
import pandas as pd
from wearwatch.data import COLUMNS, LABELS

out = _path.ROOT / "data" / "fake"
out.mkdir(parents=True, exist_ok=True)
(out / "FAKE_DATA.txt").write_text("Synthetic signals for testing. Not WEAR.\n")
world = np.random.default_rng(0)
freq = world.uniform(0.5, 4, (19, 12))
amp = world.uniform(0.1, 1.5, (19, 12))
grav = world.uniform(-1, 1, (19, 12))
for s in range(18):
    rng = np.random.default_rng(100 + s)
    person_f, person_a = rng.normal(1, 0.12), rng.normal(1, 0.2, 12)
    xs, names = [], []
    for c in rng.permutation(np.arange(1, 19)):
        for k, sec in ((0, 8), (c, 20)):
            t = np.arange(sec * 50)[:, None] / 50
            a = 0.1 if k == 0 else amp[k] * person_a
            xs.append(grav[k] + a * np.sin(2 * np.pi * freq[k] * person_f * t) + rng.normal(0, 0.4, (len(t), 12)))
            names += [None if k == 0 else LABELS[k]] * len(t)
    df = pd.DataFrame(np.concatenate(xs).round(4), columns=COLUMNS)
    df.insert(0, "sbj_id", s)
    df["label"] = names
    df.to_csv(out / f"sbj_{s}.csv", index=False)
print("Fake data written to", out)
