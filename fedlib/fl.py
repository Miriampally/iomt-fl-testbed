"""Federated engine: selection, local training, attacks, compression, robust aggregation, DP, secure aggregation,
communication/time accounting. Simulates the wire protocol in-process; the same `client_update` is what runs on a Pi."""
from dataclasses import dataclass, field, asdict
import time
import numpy as np
from .model import MLP, local_train, metrics
from . import privacy as P


@dataclass
class FLConfig:
    rounds: int = 50
    frac: float = 0.5                  # fraction of clients per round
    local_epochs: int = 2
    batch: int = 32
    lr: float = 0.05
    algo: str = "fedavg"               # fedavg | fedprox
    mu: float = 0.01
    aggregator: str = "fedavg"         # fedavg | median | trimmed | krum
    trim_beta: float = 0.2
    krum_f_frac: float = 0.2           # ASSUMED upper bound on attackers (defender does not know the true number)
    selection: str = "random"          # random | comm_aware
    explore: float = 0.2               # eps-greedy exploration for comm_aware
    age_boost: float = 0.1             # fairness term: score *= 1 + age_boost * rounds_since_selected
    compression: str = "none"          # none | q8 | topk | topk_q8
    topk_frac: float = 0.1
    dp_clip: float = 0.0               # 0 => no clipping / DP
    dp_sigma: float = 0.0              # noise multiplier (std = sigma*clip on the SUM)
    dp_delta: float = 1e-5
    secagg: bool = False
    attack: str = "none"               # none | labelflip | signflip | noise
    mal_frac: float = 0.0
    attack_scale: float = 5.0
    eval_every: int = 5
    seed: int = 0


def make_links(K, rng, profile=None):
    """Per-client link/compute profile. Simulated by default; `profile` (list of dicts from pi_client_benchmark.py /
    merge_profiles.py) overrides the simulation field-by-field, cycling over devices if fewer than K are given."""
    sim = [dict(bw_mbps=float(np.clip(rng.lognormal(np.log(8), 0.9), 0.5, 50)),   # uplink Mbit/s
                loss=float(np.clip(rng.beta(1.5, 30), 0, 0.2)),
                rtt_ms=float(rng.uniform(10, 120)),
                compute_s_per_sample=float(rng.uniform(0.4, 1.6) * 2e-4)) for _ in range(K)]
    if profile:
        for k in range(K):
            sim[k].update({a: v for a, v in profile[k % len(profile)].items()
                           if a in ("bw_mbps", "loss", "rtt_ms", "compute_s_per_sample")})
    return sim


# ---------------- compression ----------------
def compress(delta, resid, cfg):
    """Return (reconstructed_delta, new_residual, uplink_bytes). Error feedback keeps what was dropped."""
    d = delta.size
    if cfg.compression == "none":
        return delta, resid, 4 * d
    x = delta + (resid if resid is not None else 0)
    out = x
    nbytes = 4 * d
    if cfg.compression in ("topk", "topk_q8"):
        k = max(1, int(cfg.topk_frac * d))
        idx = np.argpartition(np.abs(x), -k)[-k:]
        sp = np.zeros_like(x); sp[idx] = x[idx]
        out, nbytes = sp, k * (4 + 4)
    if cfg.compression in ("q8", "topk_q8"):
        nz = out != 0
        scale = float(np.abs(out).max()) / 127.0 + 1e-12
        q = np.round(out / scale).clip(-127, 127)
        out = (q * scale).astype(np.float32)
        nbytes = (int(nz.sum()) * (1 + 4) + 4) if cfg.compression == "topk_q8" else d + 4
    return out.astype(np.float32), (x - out).astype(np.float32), nbytes


# ---------------- robust aggregation ----------------
def aggregate(D, wts, cfg):
    m = len(D)
    if cfg.aggregator == "fedavg":
        return (wts[:, None] * D).sum(0) / wts.sum()
    if cfg.aggregator == "median":
        return np.median(D, axis=0)
    if cfg.aggregator == "trimmed":
        k = int(cfg.trim_beta * m)
        S = np.sort(D, axis=0)
        return S[k:m - k].mean(0) if m - 2 * k > 0 else S.mean(0)
    if cfg.aggregator == "krum":                      # multi-Krum
        f = max(1, int(cfg.krum_f_frac * m))          # fixed assumption - never the true attacker count
        n_keep = max(1, m - f - 2)
        dist = ((D[:, None, :] - D[None, :, :]) ** 2).sum(-1)
        scores = np.sort(dist, axis=1)[:, 1:n_keep + 1].sum(1) if m > 2 else dist.sum(1)
        sel = np.argsort(scores)[:max(1, m - f)]
        return D[sel].mean(0)
    raise ValueError(cfg.aggregator)


class Federation:
    def __init__(self, X, y, parts_tr, parts_te, cfg: FLConfig, d_h=64, links=None):
        self.X, self.y, self.cfg = X, y, cfg
        self.tr, self.te = parts_tr, parts_te
        self.K = len(parts_tr)
        self.rng = np.random.default_rng(cfg.seed)
        self.model = MLP(X.shape[1], d_h)
        self.w = self.model.init_params(self.rng)
        self.links = make_links(self.K, self.rng, links)
        self.resid = [None] * self.K
        self.last_loss = np.full(self.K, 10.0)
        self.last_sel = np.zeros(self.K)
        self.part_count = np.zeros(self.K)
        n_mal = int(round(cfg.mal_frac * self.K)) if cfg.attack != "none" else 0
        self.mal = set(self.rng.permutation(self.K)[:n_mal].tolist())
        self.hist, self.cum_up, self.cum_down, self.cum_time = [], 0, 0, 0.0
        if cfg.secagg and (cfg.aggregator != "fedavg" or cfg.compression != "none"):
            raise ValueError("secure aggregation is incompatible with robust aggregators and sparse/quantised uploads "
                             "(the server cannot inspect or align individual updates) - this is a real trade-off")
        self.te_all = np.concatenate(parts_te)

    # ----- selection -----
    def est_time(self, k, up_bytes):
        L = self.links[k]
        comp = L["compute_s_per_sample"] * len(self.tr[k]) * self.cfg.local_epochs
        comm = (up_bytes * 8 / (L["bw_mbps"] * 1e6)) / max(1e-3, 1 - L["loss"]) + L["rtt_ms"] / 1e3
        return comp + comm

    def select(self, t):
        m = max(2, int(round(self.cfg.frac * self.K)))
        if self.cfg.selection == "random":
            return self.rng.choice(self.K, m, replace=False)
        est_bytes = 4 * self.model.size * (self.cfg.topk_frac * 2 if "topk" in self.cfg.compression else 1)
        score = np.array([len(self.tr[k]) * self.last_loss[k] / self.est_time(k, est_bytes) for k in range(self.K)])
        score *= 1 + self.cfg.age_boost * (t - self.last_sel)
        n_exp = int(round(self.cfg.explore * m))
        top = list(np.argsort(-score)[:m - n_exp])
        rest = [k for k in range(self.K) if k not in top]
        top += list(self.rng.choice(rest, n_exp, replace=False)) if n_exp else []
        return np.array(top)

    # ----- one client's work (this is what runs on a Raspberry Pi) -----
    def client_update(self, k, w_global, rng):
        idx = self.tr[k]
        Xk, yk = self.X[idx], self.y[idx]
        if self.cfg.attack == "labelflip" and k in self.mal:
            yk = 1 - yk
        mu = self.cfg.mu if self.cfg.algo == "fedprox" else 0.0
        w_loc, loss = local_train(self.model, w_global, Xk, yk, self.cfg.local_epochs, self.cfg.batch, self.cfg.lr, rng, mu)
        delta = w_loc - w_global
        if k in self.mal and self.cfg.attack == "signflip":
            delta = -self.cfg.attack_scale * delta
        if k in self.mal and self.cfg.attack == "noise":          # random-direction update with boosted norm
            delta = (self.cfg.attack_scale * np.linalg.norm(delta) / np.sqrt(delta.size)
                     * rng.standard_normal(delta.size)).astype(np.float32)
        return delta, loss

    def run_round(self, t):
        cfg = self.cfg
        sel = self.select(t)
        D, wts, up_bytes, times = [], [], [], []
        for k in sel:
            delta, loss = self.client_update(k, self.w, self.rng)
            self.last_loss[k] = loss
            if cfg.dp_clip > 0:
                delta, _ = P.clip_l2(delta, cfg.dp_clip)
            delta, self.resid[k], nb = compress(delta, self.resid[k], cfg)
            if cfg.secagg:
                nb = P.secagg_overhead_bytes(len(sel), self.model.size)
            D.append(delta); wts.append(len(self.tr[k])); up_bytes.append(nb)
            times.append(self.est_time(k, nb))
            self.last_sel[k] = t; self.part_count[k] += 1
        D = np.stack(D); wts = np.array(wts, float)
        if cfg.dp_clip > 0:
            wts = np.ones_like(wts)                       # uniform weights bound the sensitivity
        if cfg.secagg:                                    # server only sees masked uploads; uniform mean
            tot, _ = P.secure_aggregate_sum(list(D), round_seed=cfg.seed * 1000 + t)
            agg = tot / len(sel)
        else:
            agg = aggregate(D, wts, cfg)
        if cfg.dp_clip > 0 and cfg.dp_sigma > 0:
            agg = agg + self.rng.normal(0, cfg.dp_sigma * cfg.dp_clip / len(sel), size=agg.shape).astype(np.float32)
        self.w = (self.w + agg).astype(np.float32)
        self.cum_up += int(sum(up_bytes)); self.cum_down += 4 * self.model.size * len(sel)
        self.cum_time += max(times) + 4 * self.model.size * 8 / (min(self.links[k]["bw_mbps"] for k in sel) * 20e6)

    def evaluate(self):
        yp = self.model.predict(self.w, self.X[self.te_all])
        g = metrics(self.y[self.te_all], yp)
        per = [float((self.model.predict(self.w, self.X[i]) == self.y[i]).mean()) for i in self.te]
        g.update(worst_client_acc=min(per), mean_client_acc=float(np.mean(per)))
        return g

    def fit(self):
        t0 = time.time()
        for t in range(1, self.cfg.rounds + 1):
            self.run_round(t)
            if t % self.cfg.eval_every == 0 or t == self.cfg.rounds:
                e = self.evaluate()
                e.update(round=t, cum_up_MB=self.cum_up / 1e6, cum_down_MB=self.cum_down / 1e6,
                         cum_total_MB=(self.cum_up + self.cum_down) / 1e6, sim_time_s=self.cum_time)
                self.hist.append(e)
        out = dict(self.hist[-1]); out["wall_s"] = time.time() - t0
        if self.cfg.dp_clip > 0 and self.cfg.dp_sigma > 0:
            q = max(2, int(round(self.cfg.frac * self.K))) / self.K
            out["epsilon"] = P.dp_epsilon(q, self.cfg.dp_sigma, self.cfg.rounds, self.cfg.dp_delta)
        sel_share = self.part_count / max(1, self.part_count.sum())
        out["participation_gini"] = float(np.abs(sel_share[:, None] - sel_share[None, :]).sum() / (2 * self.K * sel_share.sum() + 1e-12))
        return out


def rounds_to_target(hist, target, key="acc"):
    for h in hist:
        if h[key] >= target:
            return h
    return None
