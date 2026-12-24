"""Load WEAR inertial CSVs, cut them into 1-second windows, and reduce the sensing budget."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

RATE = 50          # Hz, as distributed
WINDOW = 50        # 1 second
STRIDE = 25        # 50 % overlap, as in the WEAR benchmark

LABELS = [
    "null", "jogging", "jogging (rotating arms)", "jogging (skipping)", "jogging (sidesteps)",
    "jogging (butt-kicks)", "stretching (triceps)", "stretching (lunging)", "stretching (shoulders)",
    "stretching (hamstrings)", "stretching (lumbar rotation)", "push-ups", "push-ups (complex)",
    "sit-ups", "sit-ups (complex)", "burpees", "lunges", "lunges (complex)", "bench-dips",
]
LABEL_ID = {n: i for i, n in enumerate(LABELS)}

SENSORS = ["right_arm", "right_leg", "left_leg", "left_arm"]
COLUMNS = [f"{s}_acc_{a}" for s in SENSORS for a in "xyz"]
PLACEMENTS = {                       # which watches the model may use -> channel indices
    "all4": list(range(12)),
    "wrist+ankle": [0, 1, 2, 3, 4, 5],
    "wrist": [0, 1, 2],              # right wrist: the only setup one normal smartwatch can run alone
}
RATES = {50: 1, 25: 2, 10: 5}        # Hz -> how many 50 Hz samples are averaged into one

# sbj_18 and above are the benchmark's extra test recordings. Two of them are people who are
# already in sbj_0..17, so mixing them into cross-validation would leak identity.
MAIN_SUBJECTS = range(18)


def find_csvs(root):
    """Newest-to-oldest layouts differ, so search; prefer a 50hz folder if there are several."""
    files = [f for f in Path(root).rglob("sbj_*.csv") if re.fullmatch(r"sbj_\d+\.csv", f.name)]
    out = {}
    for f in sorted(files, key=lambda f: ("50hz" not in f.parts, len(f.parts), str(f))):
        out.setdefault(int(f.stem.split("_")[1]), f)
    return dict(sorted(out.items()))


def load_subject(path):
    df = pd.read_csv(path, low_memory=False)
    missing = [c for c in COLUMNS + ["label"] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}. Found: {list(df.columns)}")
    names = df["label"].fillna("null").astype(str)
    unknown = sorted(set(names) - set(LABEL_ID))
    if unknown:
        raise ValueError(f"{path}: unknown labels {unknown}")
    x = df[COLUMNS].to_numpy(np.float32)
    return np.nan_to_num(x), names.map(LABEL_ID).to_numpy(np.int64)


def windows(x, y):
    """-> (N, WINDOW, 12), (N,). A window takes the label of its last sample (WEAR convention)."""
    starts = np.arange(0, len(x) - WINDOW, STRIDE)
    idx = starts[:, None] + np.arange(WINDOW)
    return x[idx], y[starts + WINDOW - 1]


def reduce(win, placement, rate):
    """Keep some watches and average groups of samples, imitating a slower, low-passed sensor."""
    k = RATES[rate]
    win = win[:, :, PLACEMENTS[placement]]
    n, t, c = win.shape
    return win.reshape(n, t // k, k, c).mean(2)


def unwindow(pred, length):
    """One prediction per window -> one per sample (each window owns its first STRIDE samples,
    the last one runs to the end), so scores are computed like the WEAR benchmark code."""
    out = np.repeat(pred, STRIDE)[:length]
    return np.concatenate([out, np.full(length - len(out), pred[-1])])


def folds(subjects, k, seed=0):
    """Split PEOPLE, not windows, into k groups."""
    order = np.random.default_rng(seed).permutation(sorted(subjects))
    return [sorted(int(s) for s in part) for part in np.array_split(order, k)]


class Wear:
    def __init__(self, root):
        self.root = Path(root)
        self.fake = any(self.root.rglob("FAKE_DATA.txt"))
        self.files = {s: f for s, f in find_csvs(root).items() if s in MAIN_SUBJECTS}
        if not self.files:
            raise SystemExit(f"No sbj_*.csv files found under {root}. See README, 'Get the data'.")
        self.win, self.lab, self.truth = {}, {}, {}
        for s, f in self.files.items():
            x, y = load_subject(f)
            self.win[s], self.lab[s] = windows(x, y)
            self.truth[s] = y

    @property
    def tag(self):
        return "FAKE" if self.fake else "wear"

    def stack(self, subjects, placement, rate):
        x = np.concatenate([reduce(self.win[s], placement, rate) for s in subjects])
        return x, np.concatenate([self.lab[s] for s in subjects])
