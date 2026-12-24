import numpy as np
import pytest
import torch
from wearwatch import compress, data, mcu, metrics
from wearwatch.model import WatchNet, cost, scaled


def tiny(in_ch=3, samples=50, channels=(8, 12, 12, 12), seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = WatchNet(in_ch, channels)
    raw = rng.normal(0.3, 2.0, (64, samples, in_ch)).astype(np.float32)
    mean, std = raw.mean((0, 1)), raw.std((0, 1))
    net.train()
    for _ in range(20):
        net(torch.from_numpy((raw - mean) / std))         # gives BatchNorm real statistics
    return net.eval(), raw, mean, std


def test_no_person_is_in_train_and_test():
    f = data.folds(range(18), 6)
    assert sorted(sum(f, [])) == list(range(18)) and all(len(p) == 3 for p in f)


def test_windows_and_unwindow():
    y = np.arange(130)
    x = np.zeros((130, 12), np.float32)
    w, lab = data.windows(x, y)
    assert w.shape == (4, 50, 12) and lab.tolist() == [49, 74, 99, 124]
    u = data.unwindow(np.array([1, 2, 3, 4]), 130)
    assert len(u) == 130 and u[24] == 1 and u[25] == 2 and u[-1] == 4


def test_reduce_averages_time_and_picks_sensors():
    w = np.arange(50 * 12, dtype=np.float32).reshape(1, 50, 12)
    r = data.reduce(w, "wrist", 10)
    assert r.shape == (1, 10, 3) and r[0, 0, 0] == w[0, :5, 0].mean()


def test_f1_by_hand():
    cm = metrics.confusion(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 3)
    f = metrics.f1(cm)
    assert np.allclose(f[:2], [2 / 3, 4 / 5]) and np.isnan(f[2])


def test_pruning_removed_filters_were_zero_means_same_output():
    """If the filters that get removed contribute nothing, pruning must not change the output."""
    net, raw, *_ = tiny()
    small = (4, 6, 6, 6)
    with torch.no_grad():
        for conv, bn, k in zip(net.convs, net.bns, small):
            conv.weight[k:] = 0
            bn.weight[k:] = 0
            bn.bias[k:] = 0
    x = torch.from_numpy(raw)
    assert torch.allclose(net(x), compress.prune(net, small)(x), atol=1e-5)


@pytest.mark.parametrize("in_ch,samples", [(12, 50), (3, 50), (3, 25), (6, 10)])
def test_python_pc_and_cortex_m4_agree_bit_for_bit(tmp_path, in_ch, samples):
    net, raw, mean, std = tiny(in_ch, samples)
    q = compress.quantise(net, (raw - mean) / std, mean, std)
    ref = compress.int8_logits(q, raw)
    build = mcu.write_header(q, samples, tmp_path)
    assert np.array_equal(ref, mcu.run_on_host(build, raw))
    m4, instructions, flash, ram = mcu.run_on_m4(mcu.compile_m4(build), raw[:4])
    assert np.array_equal(ref[:4], m4)
    c = cost(in_ch, net.channels, samples)
    assert instructions > c["macs"] and flash > c["flash"] and ram >= c["ram"]


def test_int8_is_close_to_float():
    net, raw, mean, std = tiny()
    x = (raw - mean) / std
    q = compress.quantise(net, x, mean, std)
    same = compress.int8_predict(q, raw) == net(torch.from_numpy(x)).argmax(1).numpy()
    assert same.mean() > 0.9


def test_cost_matches_parameter_count():
    ch = scaled(0.5)
    weights = sum(c.weight.numel() for c in WatchNet(3, ch).convs) + ch[-1] * 19
    assert cost(3, ch, 50)["flash"] == weights + 8 * sum(ch) + 4 * 19 + 8 * 3
