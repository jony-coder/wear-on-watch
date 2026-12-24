"""Train and compress everything with people-disjoint cross-validation. Safe to stop and restart."""
import _path
import argparse
import json
import pickle
import time
import numpy as np
from wearwatch import compress
from wearwatch.data import PLACEMENTS, RATES, Wear, folds
from wearwatch.model import BASE, DeepConvLSTM, WatchNet, scaled
from wearwatch.train import device, fit, predict, standardiser

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/wear")
p.add_argument("--folds", type=int, default=6, help="18 = leave one person out, like the WEAR paper")
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--finetune", type=int, default=10, help="epochs after pruning")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--reference", action="store_true", help="also train the uncompressed DeepConvLSTM")
p.add_argument("--quick", action="store_true", help="2 folds, 2 epochs: only checks that it runs")
a = p.parse_args()
if a.quick:
    a.folds, a.epochs, a.finetune = 2, 2, 1

data = Wear(a.data)
out = _path.ROOT / "runs" / (data.tag + ("_quick" if a.quick else ""))
out.mkdir(parents=True, exist_ok=True)
settings = dict(folds=a.folds, epochs=a.epochs, finetune=a.finetune, seed=a.seed, people=list(data.files))
sfile = out / "settings.json"
if sfile.exists() and json.loads(sfile.read_text()) != settings:
    raise SystemExit(f"{out} holds runs with other settings. Delete or rename that folder first.")
sfile.write_text(json.dumps(settings))

SENSING = [(pl, r) for pl in PLACEMENTS for r in RATES]
COMPRESS = [("all4", 50), ("wrist", 50)]
RATIOS = (0.5, 0.75)
names = [f"{p}_{r}hz" for p, r in SENSING] + [f"{p}_{r}hz_{k}{int(x * 100)}" for p, r in COMPRESS
                                                for x in RATIOS for k in ("prune", "small")]
names += ["deepconvlstm_all4_50hz"] * a.reference
pending = sum(not (out / n / f"fold_{f}.pkl").exists() for n in names for f in range(a.folds))
todo = a.folds * (len(SENSING) + len(COMPRESS) * 2 * len(RATIOS) + a.reference)
done, spent, trained = 0, 0.0, 0
print(f"{device()} | {len(data.files)} people | {a.folds} folds | {todo} models")


def job(name, fold, placement, rate, build):
    """Train one model unless it is already on disk; store predictions for the held-out people."""
    global done, spent, trained
    done += 1
    path = out / name / f"fold_{fold}.pkl"
    if path.exists():
        return
    t0 = time.time()
    test = parts[fold]
    train = [s for s in data.files if s not in test]
    raw, y = data.stack(train, placement, rate)
    mean, std = standardiser(raw)
    x = (raw - mean) / std
    model = build(x, y)
    res = dict(name=name, placement=placement, rate=rate, test=test, pred={}, pred_int8={})
    q = None
    if isinstance(model, WatchNet):
        pick = np.random.default_rng(a.seed).choice(len(x), min(2000, len(x)), replace=False)
        q = compress.quantise(model, x[pick], mean, std)
        res |= dict(channels=model.channels, in_ch=raw.shape[2], samples=raw.shape[1], q=q)
    for s in test:
        r, _ = data.stack([s], placement, rate)
        res["pred"][s] = predict(model, (r - mean) / std).astype(np.int8)
        if q:
            res["pred_int8"][s] = compress.int8_predict(q, r).astype(np.int8)
    res["state"] = model.state_dict()
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(res))
    tmp.rename(path)                                   # never leaves a half-written result
    spent += time.time() - t0
    trained += 1
    acc = np.mean([np.mean(res["pred"][s] == data.lab[s]) for s in test])
    print(f"[{done}/{todo}] fold {fold} {name:22s} window acc {acc:.3f}  {time.time() - t0:4.0f}s  "
          f"about {spent / trained * (pending - trained) / 60:.0f} min left", flush=True)


def full_model(name, fold):
    res = pickle.loads((out / name / f"fold_{fold}.pkl").read_bytes())
    m = WatchNet(res["in_ch"], res["channels"])
    m.load_state_dict(res["state"])
    return m


parts = folds(data.files, a.folds, a.seed)
for fold in range(a.folds):
    seed = a.seed * 1000 + fold
    for pl, r in SENSING:
        job(f"{pl}_{r}hz", fold, pl, r, lambda x, y: fit(WatchNet(x.shape[2]), x, y, a.epochs, seed=seed))
    for pl, r in COMPRESS:
        base = f"{pl}_{r}hz"
        for ratio in RATIOS:
            pct = int(ratio * 100)
            job(f"{base}_prune{pct}", fold, pl, r, lambda x, y: fit(
                compress.prune(full_model(base, fold), scaled(ratio)), x, y, a.finetune, lr=3e-4, seed=seed))
            # Control: same size, never pruned, same total number of epochs. Is pruning worth it at all?
            job(f"{base}_small{pct}", fold, pl, r, lambda x, y: fit(
                WatchNet(x.shape[2], scaled(ratio)), x, y, a.epochs + a.finetune, seed=seed))
    if a.reference:
        job("deepconvlstm_all4_50hz", fold, "all4", 50,
            lambda x, y: fit(DeepConvLSTM(x.shape[2]), x, y, a.epochs, seed=seed))
print("Done. Next: python scripts/04_to_watch.py")
