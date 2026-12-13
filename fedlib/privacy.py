"""Privacy tools: delta clipping, Gaussian noise + RDP accountant, pairwise-mask secure aggregation, MIA."""
import math
import numpy as np


# ---------------- Differential privacy ----------------
def clip_l2(delta, S):
    n = float(np.linalg.norm(delta))
    return delta * min(1.0, S / (n + 1e-12)), n


def rdp_sampled_gaussian(q, sigma, alpha):
    """RDP of the Poisson-subsampled Gaussian mechanism at integer order alpha (Mironov et al. 2019)."""
    if q >= 1.0:
        return alpha / (2.0 * sigma ** 2)
    logs = []
    for k in range(alpha + 1):
        logc = math.lgamma(alpha + 1) - math.lgamma(k + 1) - math.lgamma(alpha - k + 1)
        logs.append(logc + (alpha - k) * math.log1p(-q) + (k * math.log(q) if k else 0.0)
                    + (k * k - k) / (2.0 * sigma ** 2))
    m = max(logs)
    return (m + math.log(sum(math.exp(l - m) for l in logs))) / (alpha - 1)


def dp_epsilon(q, sigma, steps, delta=1e-5, alphas=tuple(range(2, 129))):
    """(epsilon, delta) after `steps` rounds of client-level DP-FedAvg (simple RDP->DP conversion, conservative).
    NOTE: assumes Poisson client sampling with rate q; with fixed-size sampling this is an approximation."""
    if sigma <= 0:
        return float("inf")
    best = float("inf")
    for a in alphas:
        eps = steps * rdp_sampled_gaussian(q, sigma, a) + math.log(1.0 / delta) / (a - 1)
        best = min(best, eps)
    return best


# ---------------- Secure aggregation (pairwise additive masking) ----------------
FRAC_BITS = 16
MOD = 1 << 32


def _encode(x):
    return (np.round(x.astype(np.float64) * (1 << FRAC_BITS)).astype(np.int64)) % MOD


def _decode(v, n_clients):
    v = v % MOD
    v = np.where(v >= MOD // 2, v - MOD, v)
    return v.astype(np.float64) / (1 << FRAC_BITS)


def _mask(seed_i, seed_j, d):
    rng = np.random.default_rng([seed_i, seed_j])
    return rng.integers(0, MOD, size=d, dtype=np.int64)


def secure_aggregate_sum(deltas, round_seed):
    """Simulate Bonawitz-style pairwise masking (no dropout handling).
    Each client i uploads  enc(x_i) + sum_{j>i} m_ij - sum_{j<i} m_ji  (mod 2^32); the server only ever sees
    masked vectors, and their sum equals the sum of the plaintext updates. Returns (sum, masked_uploads)."""
    m, d = len(deltas), len(deltas[0])
    masked = []
    for i in range(m):
        v = _encode(deltas[i])
        for j in range(m):
            if j == i:
                continue
            a, b = (i, j) if i < j else (j, i)
            mk = _mask(round_seed * 100003 + a, round_seed * 100003 + b, d)
            v = (v + mk) % MOD if i < j else (v - mk) % MOD
        masked.append(v)
    total = np.zeros(d, np.int64)
    for v in masked:
        total = (total + v) % MOD
    return _decode(total, m).astype(np.float32), masked


def secagg_overhead_bytes(m, d):
    """Per-client upload: d int32 words + (m-1) pairwise key agreements (32 B public key each)."""
    return 4 * d + 32 * (m - 1)


# ---------------- Membership inference (loss-threshold attack, Yeom et al.) ----------------
def auc(scores_pos, scores_neg):
    """Mann-Whitney AUC with average ranks for ties (ties matter: saturated losses are often exactly 0)."""
    from scipy.stats import rankdata
    s = np.concatenate([scores_pos, scores_neg])
    r = rankdata(s)
    n1, n0 = len(scores_pos), len(scores_neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mia_auc(model, w, X_mem, y_mem, X_non, y_non, n=2000, seed=0):
    """AUC of 'lower loss => member'. 0.5 = no leakage."""
    rng = np.random.default_rng(seed)
    a = rng.choice(len(y_mem), min(n, len(y_mem)), replace=False)
    b = rng.choice(len(y_non), min(n, len(y_non)), replace=False)
    lm = model.loss_per_sample(w, X_mem[a], y_mem[a])
    ln = model.loss_per_sample(w, X_non[b], y_non[b])
    return auc(-lm, -ln)
