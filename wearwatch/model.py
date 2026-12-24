import torch
import torch.nn as nn

KERNEL = 5
STRIDES = (1, 2, 2, 1)
BASE = (32, 64, 64, 64)


class WatchNet(nn.Module):
    """Four 1-D conv layers, average over time, one linear layer.

    No LSTM on purpose: convolutions prune cleanly and need little RAM.
    Input: (batch, time, channels), already standardised."""

    def __init__(self, in_ch, channels=BASE, classes=19, dropout=0.3):
        super().__init__()
        self.channels = tuple(channels)
        self.convs, self.bns = nn.ModuleList(), nn.ModuleList()
        c = in_ch
        for o, s in zip(self.channels, STRIDES):
            self.convs.append(nn.Conv1d(c, o, KERNEL, stride=s, padding=KERNEL // 2, bias=False))
            self.bns.append(nn.BatchNorm1d(o))
            c = o
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(c, classes)

    def forward(self, x):
        x = x.transpose(1, 2)
        for conv, bn in zip(self.convs, self.bns):
            x = torch.relu(bn(conv(x)))
        return self.fc(self.drop(x.mean(2)))


class DeepConvLSTM(nn.Module):
    """Reference model (Ordonez & Roggen 2016, one LSTM layer). It is NOT compressed or put on the
    watch; it only shows whether WatchNet starts from a reasonable accuracy."""

    def __init__(self, in_ch, classes=19, filters=64, kernel=9, units=128, dropout=0.5):
        super().__init__()
        layers, c = [], 1
        for _ in range(4):
            layers += [nn.Conv2d(c, filters, (kernel, 1)), nn.ReLU()]
            c = filters
        self.conv = nn.Sequential(*layers)
        self.lstm = nn.LSTM(filters * in_ch, units, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(units, classes)

    def forward(self, x):
        x = self.conv(x.unsqueeze(1))                   # (B, F, T, C)
        x = x.permute(0, 2, 1, 3).flatten(2)
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1]))


def scaled(ratio):
    """Channel counts after removing `ratio` of the filters."""
    return tuple(max(1, round(c * (1 - ratio))) for c in BASE)


def cost(in_ch, channels, samples, classes=19):
    """MACs per window, bytes of int8 weights (+ int32 biases + float scales), bytes of activation RAM."""
    macs = flash = 0
    c, t = in_ch, samples
    sizes = [t * c]
    for o, s in zip(channels, STRIDES):
        t = -(-t // s)
        macs += t * o * c * KERNEL
        flash += o * c * KERNEL + 4 * o + 4 * o
        c = o
        sizes.append(t * c)
    macs += c * classes
    flash += c * classes + 4 * classes + 8 * in_ch      # input offsets and scales
    ram = max(sizes[0::2]) + max(sizes[1::2]) + 4 * c + 4 * classes   # ping-pong buffers + pooled sums
    return dict(macs=macs, flash=flash, ram=ram)
