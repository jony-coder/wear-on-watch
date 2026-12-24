import numpy as np
import torch
import torch.nn as nn


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def standardiser(x):
    """Per-channel mean and std, from training people only."""
    return x.mean((0, 1)), x.std((0, 1)) + 1e-6


def class_weights(y, classes=19):
    """Balanced weights (null dominates WEAR). Classes absent from training get weight 0."""
    n = np.bincount(y, minlength=classes).astype(np.float64)
    w = np.where(n > 0, len(y) / (np.maximum(n, 1) * (n > 0).sum()), 0)
    return torch.tensor(w, dtype=torch.float32)


def fit(model, x, y, epochs, lr=1e-3, batch=256, seed=0, dev=None):
    """Fixed number of epochs, last checkpoint. Test people are never looked at, so there is no
    early stopping on them and no 'best epoch' picking."""
    dev = dev or device()
    torch.manual_seed(seed)
    model = model.to(dev).train()
    x, y = torch.as_tensor(x).to(dev), torch.as_tensor(y).to(dev)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y.cpu().numpy()).to(dev))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    steps = max(1, len(x) // batch) * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    gen, done = torch.Generator().manual_seed(seed), 0
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=gen).to(dev)
        for i in range(max(1, len(x) // batch)):
            j = perm[i * batch:(i + 1) * batch]
            loss = loss_fn(model(x[j]), y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            done += 1
    return model.cpu().eval()


@torch.no_grad()
def predict(model, x, batch=4096):
    dev = device()
    model = model.to(dev).eval()
    out = [model(torch.as_tensor(x[i:i + batch]).to(dev)).argmax(1).cpu() for i in range(0, len(x), batch)]
    model.cpu()
    return torch.cat(out).numpy()
