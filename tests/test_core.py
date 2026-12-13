"""Correctness tests. Run: python -m pytest -q tests  (or python tests/test_core.py)"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from fedlib.model import MLP
from fedlib.data import make_synthetic
from fedlib.partition import make_partition, split_train_test, label_skew
from fedlib.fl import Federation, FLConfig, compress
from fedlib import privacy as P


def test_gradient_check():
    rng = np.random.default_rng(0); m = MLP(10, 8)
    w = m.init_params(rng); X = rng.normal(size=(16, 10)).astype(np.float32); y = rng.integers(0, 2, 16)
    _, g = m.loss_grad(w, X, y)
    for i in rng.choice(m.size, 10, replace=False):
        e = np.zeros_like(w); e[i] = 1e-2
        num = (m.loss_grad(w + e, X, y)[0] - m.loss_grad(w - e, X, y)[0]) / 2e-2
        assert abs(num - g[i]) < 5e-3, (i, num, g[i])


def test_secagg_exact_and_masked():
    rng = np.random.default_rng(1)
    D = [rng.normal(0, 0.1, 500).astype(np.float32) for _ in range(6)]
    tot, masked = P.secure_aggregate_sum(D, round_seed=7)
    assert np.abs(tot - np.sum(D, 0)).max() < 1e-3                  # exact up to 2^-16 fixed-point
    # a single masked upload is statistically unrelated to the plaintext (uniform in Z_2^32)
    assert abs(np.corrcoef(masked[0].astype(float), P._encode(D[0]).astype(float))[0, 1]) < 0.15


def test_auc_ties_and_ordering():
    assert abs(P.auc(np.zeros(500), np.zeros(500)) - 0.5) < 1e-9          # all ties -> exactly 0.5
    assert P.auc(np.arange(100) + 1000.0, np.arange(100)) > 0.99


def test_dp_accountant_sane():
    e1 = P.dp_epsilon(1.0, 1.0, 100); e2 = P.dp_epsilon(1.0, 2.0, 100)
    assert e2 < e1                                                  # more noise -> smaller epsilon
    assert P.dp_epsilon(0.1, 1.0, 100) < e1                         # subsampling amplifies privacy
    # closed form check for q=1: RDP(alpha)=alpha/(2 sigma^2)
    assert abs(P.rdp_sampled_gaussian(1.0, 2.0, 8) - 8 / 8) < 1e-9


def test_clipping_and_compression():
    rng = np.random.default_rng(2); d = rng.normal(size=1000).astype(np.float32)
    c, n = P.clip_l2(d, 1.0); assert abs(np.linalg.norm(c) - 1.0) < 1e-4
    cfg = FLConfig(compression="topk", topk_frac=0.1)
    out, res, nb = compress(d, None, cfg)
    assert (out != 0).sum() == 100 and np.allclose(out + res, d, atol=1e-6) and nb == 800   # error feedback conserves mass
    cfg = FLConfig(compression="q8"); out, _, nb = compress(d, None, cfg)
    assert nb == 1004 and np.abs(out - d).max() < np.abs(d).max() / 100


def test_partitions():
    X, y, pid = make_synthetic(n_patients=12, beats=300)
    rng = np.random.default_rng(0)
    for kind in ["iid", "patient", "dir0.5", "dir0.1"]:
        parts = make_partition(kind, y, pid, 6, rng)
        assert sum(len(p) for p in parts) == len(y) and len(set(np.concatenate(parts))) == len(y)
    s_iid = label_skew(y, make_partition("iid", y, pid, 6, rng)); s_d = label_skew(y, make_partition("dir0.1", y, pid, 6, rng))
    assert s_d > s_iid + 0.1


def _fed(**kw):
    X, y, pid = make_synthetic(n_patients=12, beats=400, seed=3)
    rng = np.random.default_rng(0); parts = make_partition("iid", y, pid, 10, rng); tr, te = split_train_test(y, parts, rng)
    return Federation(X, y, tr, te, FLConfig(rounds=15, eval_every=5, **kw))


def test_learning_and_attack_defence():
    base = _fed().fit()
    assert base["acc"] > 0.75
    atk = _fed(attack="signflip", mal_frac=0.3, frac=1.0).fit()
    med = _fed(attack="signflip", mal_frac=0.3, frac=1.0, aggregator="median").fit()
    assert atk["acc"] < base["acc"] - 0.05 and med["acc"] > atk["acc"] + 0.05


def test_secagg_matches_plain():
    a = _fed(frac=1.0).fit(); b = _fed(frac=1.0, secagg=True).fit()
    assert abs(a["acc"] - b["acc"]) < 0.03
    try:
        _fed(secagg=True, aggregator="median"); assert False
    except ValueError:
        pass


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
