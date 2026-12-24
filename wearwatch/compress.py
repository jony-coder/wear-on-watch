"""Structured pruning and int8 quantisation, written out by hand so every step can be explained."""
import numpy as np
import torch
import torch.nn.functional as F
from .model import WatchNet, STRIDES, KERNEL


def prune(model, channels):
    """Keep the filters with the largest L1 norm in every layer and physically remove the rest."""
    in_ch = model.convs[0].in_channels
    new = WatchNet(in_ch, channels, model.fc.out_features)
    prev = torch.arange(in_ch)
    with torch.no_grad():
        for conv, bn, nconv, nbn in zip(model.convs, model.bns, new.convs, new.bns):
            score = conv.weight.abs().sum((1, 2))
            keep = score.topk(nconv.out_channels).indices.sort().values
            nconv.weight.copy_(conv.weight[keep][:, prev])
            for a in ("weight", "bias", "running_mean", "running_var"):
                getattr(nbn, a).copy_(getattr(bn, a)[keep])
            prev = keep
        new.fc.weight.copy_(model.fc.weight[:, prev])
        new.fc.bias.copy_(model.fc.bias)
    return new.eval()


def fold_bn(conv, bn):
    """Conv + BatchNorm -> one conv with a bias."""
    g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return (conv.weight * g[:, None, None]).detach(), (bn.bias - bn.running_mean * g).detach()


def _round(v):
    return np.floor(v + np.float32(0.5))        # same rounding rule as c/engine.c


@torch.no_grad()
def quantise(model, x_cal, mean, std):
    """Post-training int8: per-filter weight scales, one scale per activation tensor.

    x_cal: standardised calibration windows from TRAINING people.
    Returns plain numpy arrays: everything the C engine needs."""
    model = model.cpu().eval()
    x = torch.as_tensor(x_cal).transpose(1, 2)
    limit = lambda t: float(np.quantile(t.abs().numpy().ravel()[:4_000_000], 0.9999)) + 1e-9
    s_in = limit(x) / 127
    q = dict(in_scale=(1 / (std * s_in)).astype(np.float32),
             in_offset=(-mean / (std * s_in)).astype(np.float32), layers=[])
    s = s_in
    for conv, bn, stride in zip(model.convs, model.bns, STRIDES):
        w, b = fold_bn(conv, bn)
        x = torch.relu(F.conv1d(x, w, b, stride=stride, padding=KERNEL // 2))
        s_w = w.abs().amax((1, 2)).clamp(min=1e-9) / 127
        s_out = limit(x) / 127
        q["layers"].append(dict(
            w=torch.round(w / s_w[:, None, None]).to(torch.int8).numpy(),      # (out, in, k)
            b=torch.round(b.double() / (s * s_w.double())).to(torch.int32).numpy(),
            m=(s * s_w / s_out).numpy().astype(np.float32), stride=stride))
        s = s_out
    # The device sums over time instead of averaging; the factor T goes into the bias scale.
    T = x.shape[2]
    s_fc = float(model.fc.weight.abs().max()) / 127
    q["fc_w"] = torch.round(model.fc.weight / s_fc).to(torch.int8).numpy()
    q["fc_b"] = torch.round(model.fc.bias.double() * T / (s * s_fc)).to(torch.int32).numpy()
    return q


def quantise_input(q, raw):
    """Raw accelerometer values -> int8, in float32 exactly as on the device."""
    v = raw.astype(np.float32) * q["in_scale"] + q["in_offset"]
    return np.clip(_round(v), -127, 127).astype(np.int8)


@torch.no_grad()
def int8_logits(q, raw, batch=4096):
    """Integer-exact simulation of the C engine (checked bit for bit in tests/)."""
    outs = []
    for i in range(0, len(raw), batch):
        x = torch.from_numpy(quantise_input(q, raw[i:i + batch])).double().transpose(1, 2)
        for L in q["layers"]:
            acc = F.conv1d(x, torch.from_numpy(L["w"]).double(), torch.from_numpy(L["b"]).double(),
                           stride=L["stride"], padding=KERNEL // 2).numpy()
            y = acc.astype(np.float32) * L["m"][None, :, None]
            x = torch.from_numpy(np.clip(_round(y), 0, 127)).double()      # clip at 0 is the ReLU
        outs.append(x.sum(2).numpy() @ q["fc_w"].T.astype(np.float64) + q["fc_b"])
    return np.concatenate(outs).astype(np.int64)


def int8_predict(q, raw):
    return int8_logits(q, raw).argmax(1)
