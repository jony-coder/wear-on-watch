import numpy as np


def confusion(truth, pred, classes=19):
    return np.bincount(truth * classes + pred, minlength=classes ** 2).reshape(classes, classes)


def f1(cm):
    """F1 per class; nan where the person never did that activity."""
    tp, n_true, n_pred = np.diag(cm), cm.sum(1), cm.sum(0)
    return np.where(n_true > 0, 2 * tp / np.maximum(n_true + n_pred, 1), np.nan)


def person_scores(cms):
    """One macro-F1 per person: people are the independent unit here, windows are not."""
    return {s: float(np.nanmean(f1(cm))) for s, cm in cms.items()}


def paired_bootstrap(a, b, n=10_000, seed=0):
    """Mean difference a - b over the same people, with a 95 % interval from resampling people."""
    d = np.asarray(a) - np.asarray(b)
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)
