#!/usr/bin/env python3
"""Experiment suites that answer the review. Examples:
  python run_experiments.py --suite all --data mitbih --seeds 10 --rounds 50 --out results
  python run_experiments.py --suite all --data synthetic --quick      # SOFTWARE SMOKE TEST ONLY - never report
Each suite writes <suite>_runs.csv (one row per run), <suite>_summary.csv (mean/std over seeds), <suite>_stats.csv
(paired t-test / Wilcoxon / Cohen's dz) and a figure."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fedlib.data import load_data
from fedlib.partition import make_partition, split_train_test, label_skew
from fedlib.fl import Federation, FLConfig, rounds_to_target
from fedlib.model import MLP, local_train, metrics
from fedlib import privacy as P
from fedlib.io import write_csv, summarise, paired_test

KEYS = ["acc", "f1", "precision", "recall", "worst_client_acc", "cum_total_MB", "cum_up_MB", "sim_time_s", "epsilon", "mia_auc", "participation_gini", "skew", "wall_s"]


def build(data, K, kind, seed):
    (X, y, pid), src = data
    rng = np.random.default_rng(seed)
    parts = make_partition(kind, y, pid, K, rng)
    tr, te = split_train_test(y, parts, rng)
    return X, y, tr, te, label_skew(y, parts)


LINKS = None


def run(data, K, kind, seed, links=None, mia=False, **kw):
    links = links or LINKS
    X, y, tr, te, skew = build(data, K, kind, seed)
    cfg = FLConfig(seed=seed, **kw)
    fed = Federation(X, y, tr, te, cfg, links=links)
    r = fed.fit(); r["skew"] = skew
    if mia:
        mem = np.concatenate(tr); non = np.concatenate(te)
        r["mia_auc"] = P.mia_auc(fed.model, fed.w, X[mem], y[mem], X[non], y[non], seed=seed)
    return r, fed


def baselines(data, K, kind, seed, rounds, local_epochs, lr, batch):
    """Centralised and edge-only training with the same total epochs."""
    X, y, tr, te, skew = build(data, K, kind, seed)
    rng = np.random.default_rng(seed); m = MLP(X.shape[1]); w0 = m.init_params(rng)
    te_all = np.concatenate(te); epochs = rounds * local_epochs // 2     # comparable compute budget at frac=0.5
    allidx = np.concatenate(tr)
    wc, _ = local_train(m, w0, X[allidx], y[allidx], max(1, epochs), batch, lr, rng)
    cen = metrics(y[te_all], m.predict(wc, X[te_all]))
    accs = []
    for k in range(K):
        wk, _ = local_train(m, w0, X[tr[k]], y[tr[k]], max(1, epochs), batch, lr, rng)
        accs.append(metrics(y[te_all], m.predict(wk, X[te_all]))["acc"])
    return cen, float(np.mean(accs))


def suite_heterogeneity(a, data, out):
    rows = []
    for kind in ["iid", "patient", "dir0.5", "dir0.1"]:
        for algo in ["fedavg", "fedprox"]:
            for s in range(a.seeds):
                r, _ = run(data, a.clients, kind, s, rounds=a.rounds, algo=algo, frac=a.frac)
                r.update(suite="heterogeneity", setting=f"{kind}|{algo}", seed=s, partition=kind, algo=algo); rows.append(r)
        for s in range(a.seeds):
            cen, edge = baselines(data, a.clients, kind, s, a.rounds, 2, 0.05, 32)
            rows.append(dict(suite="heterogeneity", setting=f"{kind}|centralised", seed=s, partition=kind, algo="centralised", acc=cen["acc"], f1=cen["f1"], precision=cen["precision"], recall=cen["recall"]))
            rows.append(dict(suite="heterogeneity", setting=f"{kind}|edge_only", seed=s, partition=kind, algo="edge_only", acc=edge))
    write_csv(f"{out}/heterogeneity_runs.csv", rows)
    write_csv(f"{out}/heterogeneity_summary.csv", summarise(rows, ["partition", "algo"], KEYS))
    st = [paired_test(rows, f"{k}|fedprox", f"{k}|fedavg") for k in ["iid", "patient", "dir0.5", "dir0.1"]]
    st += [paired_test(rows, f"{k}|fedavg", f"{k}|centralised") for k in ["iid", "patient", "dir0.5", "dir0.1"]]
    write_csv(f"{out}/heterogeneity_stats.csv", st)
    return rows


def suite_privacy(a, data, out):
    rows = []
    settings = {"plain": {}, "clip_only": dict(dp_clip=1.0), "secagg": dict(secagg=True),
                "dp_s0.5": dict(dp_clip=1.0, dp_sigma=0.5), "dp_s1.0": dict(dp_clip=1.0, dp_sigma=1.0),
                "dp_s2.0": dict(dp_clip=1.0, dp_sigma=2.0), "dp_s4.0": dict(dp_clip=1.0, dp_sigma=4.0)}
    for name, kw in settings.items():
        for s in range(a.seeds):
            r, _ = run(data, a.clients, a.partition, s, mia=True, rounds=a.rounds, frac=a.frac, **kw)
            r.update(suite="privacy", setting=name, seed=s); rows.append(r)
    write_csv(f"{out}/privacy_runs.csv", rows)
    write_csv(f"{out}/privacy_summary.csv", summarise(rows, ["setting"], KEYS))
    write_csv(f"{out}/privacy_stats.csv", [paired_test(rows, k, "plain") for k in settings if k != "plain"])
    return rows


def suite_robustness(a, data, out):
    rows = []
    AGGS = a.aggregators.split(",")
    for atk in ["labelflip", "signflip", "noise"]:
        for frac in [0.1, 0.2, 0.3]:
            for agg in AGGS:
                for s in range(a.seeds):
                    r, _ = run(data, a.clients, a.partition, s, rounds=a.rounds, frac=1.0, attack=atk, mal_frac=frac, aggregator=agg)
                    r.update(suite="robustness", setting=f"{atk}|{frac}|{agg}", seed=s, attack=atk, mal_frac=frac, aggregator=agg); rows.append(r)
    for agg in AGGS:                                                  # no-attack cost of each defence
        for s in range(a.seeds):
            r, _ = run(data, a.clients, a.partition, s, rounds=a.rounds, frac=1.0, aggregator=agg)
            r.update(suite="robustness", setting=f"none|0|{agg}", seed=s, attack="none", mal_frac=0.0, aggregator=agg); rows.append(r)
    for s in (range(a.seeds) if "fedavg" in AGGS else []):            # DP clipping as a (weak) defence
        r, _ = run(data, a.clients, a.partition, s, rounds=a.rounds, frac=1.0, attack="signflip", mal_frac=0.2, dp_clip=1.0)
        r.update(suite="robustness", setting="signflip|0.2|clip_only", seed=s, attack="signflip", mal_frac=0.2, aggregator="fedavg+clip"); rows.append(r)
    write_csv(f"{out}/robustness_runs.csv", rows)
    write_csv(f"{out}/robustness_summary.csv", summarise(rows, ["attack", "mal_frac", "aggregator"], KEYS))
    st = [paired_test(rows, f"{atk}|{f}|{ag}", f"{atk}|{f}|fedavg") for atk in ["labelflip", "signflip", "noise"] for f in [0.1, 0.2, 0.3] for ag in AGGS if ag != "fedavg"]
    write_csv(f"{out}/robustness_stats.csv", st)
    return rows


def suite_comm(a, data, out):
    rows = []
    comps = {"none": dict(), "q8": dict(compression="q8"), "topk10": dict(compression="topk", topk_frac=0.1),
             "topk10_q8": dict(compression="topk_q8", topk_frac=0.1), "topk1_q8": dict(compression="topk_q8", topk_frac=0.01)}
    target = a.target_acc
    for sel in ["random", "comm_aware"]:
        for cname, ckw in comps.items():
            for s in range(a.seeds):
                r, fed = run(data, a.clients, a.partition, s, rounds=a.rounds, frac=a.frac, selection=sel, eval_every=1, **ckw)
                h = rounds_to_target(fed.hist, target)
                r.update(suite="comm", setting=f"{sel}|{cname}", seed=s, selection=sel, compression=cname,
                         rounds_to_target=h["round"] if h else None, MB_to_target=h["cum_total_MB"] if h else None,
                         time_to_target_s=h["sim_time_s"] if h else None, reached_target=int(h is not None))
                rows.append(r)
    write_csv(f"{out}/comm_runs.csv", rows)
    write_csv(f"{out}/comm_summary.csv", summarise(rows, ["selection", "compression"], KEYS + ["rounds_to_target", "MB_to_target", "time_to_target_s", "reached_target"]))
    st = [paired_test(rows, f"comm_aware|{c}", f"random|{c}", k) for c in comps for k in ("acc", "time_to_target_s", "worst_client_acc")]
    st += [paired_test(rows, f"random|{c}", "random|none", k) for c in comps if c != "none" for k in ("acc", "cum_total_MB")]
    write_csv(f"{out}/comm_stats.csv", st)
    return rows


def figures(out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, csv
    def load(n):
        p = f"{out}/{n}_summary.csv"
        return list(csv.DictReader(open(p))) if os.path.exists(p) else []
    h = load("heterogeneity")
    if h:
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        for algo in ["centralised", "fedavg", "fedprox", "edge_only"]:
            rr = [r for r in h if r["algo"] == algo and r.get("acc_mean")]
            order = {"iid": 0, "patient": 1, "dir0.5": 2, "dir0.1": 3}
            rr.sort(key=lambda r: order[r["partition"]])
            ax.errorbar([r["partition"] for r in rr], [100 * float(r["acc_mean"]) for r in rr], [100 * float(r.get("acc_std", 0)) for r in rr], marker="o", capsize=2, label=algo)
        ax.set_ylabel("Test accuracy (%)"); ax.set_xlabel("Client data partition"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{out}/fig_heterogeneity.png", dpi=200)
    p = load("privacy")
    if p:
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        for r in p:
            ax.errorbar(float(r["mia_auc_mean"]), 100 * float(r["acc_mean"]), 100 * float(r["acc_std"]), fmt="o", capsize=2)
            ax.annotate(r["setting"] + (f" (eps={float(r['epsilon_mean']):.1f})" if r.get("epsilon_mean") else ""), (float(r["mia_auc_mean"]), 100 * float(r["acc_mean"])), fontsize=6)
        ax.set_xlabel("Membership-inference AUC (0.5 = no leakage)"); ax.set_ylabel("Test accuracy (%)"); fig.tight_layout(); fig.savefig(f"{out}/fig_privacy_utility.png", dpi=200)
    c = load("comm")
    if c:
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        for sel, mk in [("random", "o"), ("comm_aware", "s")]:
            rr = [r for r in c if r["selection"] == sel]
            ax.scatter([float(r["cum_total_MB_mean"]) for r in rr], [100 * float(r["acc_mean"]) for r in rr], marker=mk, label=sel)
            for r in rr: ax.annotate(r["compression"], (float(r["cum_total_MB_mean"]), 100 * float(r["acc_mean"])), fontsize=6)
        ax.set_xscale("log"); ax.set_xlabel("Total traffic (MB)"); ax.set_ylabel("Test accuracy (%)"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{out}/fig_comm_tradeoff.png", dpi=200)
    r_ = load("robustness")
    if r_:
        fig, axs = plt.subplots(1, 3, figsize=(8, 2.8), sharey=True)
        for ax, atk in zip(axs, ["labelflip", "signflip", "noise"]):
            for agg in ["fedavg", "median", "trimmed", "krum"]:
                rr = sorted([r for r in r_ if r["attack"] == atk and r["aggregator"] == agg], key=lambda r: float(r["mal_frac"]))
                ax.plot([float(r["mal_frac"]) for r in rr], [100 * float(r["acc_mean"]) for r in rr], marker="o", label=agg)
            ax.set_title(atk, fontsize=8); ax.set_xlabel("malicious fraction")
        axs[0].set_ylabel("Test accuracy (%)"); axs[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(f"{out}/fig_robustness.png", dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", choices=["all", "heterogeneity", "privacy", "robustness", "comm"])
    ap.add_argument("--data", default="auto", choices=["auto", "mitbih", "synthetic"])
    ap.add_argument("--data-dir", default="mitdb")
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--partition", default="dir0.5", help="partition used by privacy/robustness/comm suites")
    ap.add_argument("--target-acc", type=float, default=0.90)
    ap.add_argument("--max-beats", type=int, default=1500, help="cap beats per MIT-BIH record (keeps Pi runs light)")
    ap.add_argument("--links", default=None, help="JSON from merge_profiles.py with measured Pi link/compute profiles")
    ap.add_argument("--aggregators", default="fedavg,median,trimmed,krum", help="robustness suite: comma list (include fedavg for paired tests)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.rounds = 3, 15
    os.makedirs(a.out, exist_ok=True)
    if a.links:
        LINKS = json.load(open(a.links))
    data = load_data(a.data, a.data_dir, a.max_beats)
    json.dump(dict(vars(a), data_source=data[1]), open(f"{a.out}/run_config.json", "w"), indent=1)
    print("data source:", data[1], "| N =", len(data[0][1]), "| abnormal rate =", round(float(data[0][1].mean()), 3))
    for name, fn in [("heterogeneity", suite_heterogeneity), ("privacy", suite_privacy), ("robustness", suite_robustness), ("comm", suite_comm)]:
        if a.suite in ("all", name):
            print("suite", name); fn(a, data, a.out)
    figures(a.out); print("done ->", a.out)
