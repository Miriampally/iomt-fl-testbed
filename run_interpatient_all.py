#!/usr/bin/env python3
"""Privacy, poisoning and communication suites under the inter-patient protocol (train DS1, test DS2).

Needs run_interpatient.py in the same folder. Every finished run is saved, so after an interruption
run the same command again and it continues.

    python run_interpatient_all.py --smoke     # synthetic data, software check only
    python run_interpatient_all.py             # real MIT-BIH

Columns: acc, f1, recall, balanced_acc = unseen DS2 patients; within_* = held-out beats of DS1 patients.
Membership inference and the 97% communication target use DS1 held-out data, never DS2.
"""
import argparse, csv, json, os, runpy, time
import numpy as np
from run_interpatient import DS1, DS2, SAME_SUBJECT, score
from fedlib.data import load_data, make_synthetic, PACED
from fedlib.partition import make_partition, split_train_test
from fedlib.fl import Federation, FLConfig, rounds_to_target
from fedlib import privacy as P
from fedlib.io import write_csv, summarise, paired_test


class InterFederation(Federation):
    clip_honest_only = 0.0          # >0: honest clients clip to this norm, attackers do not

    def client_update(self, k, w_global, rng):
        delta, loss = super().client_update(k, w_global, rng)
        if self.clip_honest_only and k not in self.mal:
            delta, _ = P.clip_l2(delta, self.clip_honest_only)
        return delta, loss

    def evaluate(self):
        within = super().evaluate()
        X2, y2, p2 = self.unseen
        out = score(self.model, self.w, X2, y2)
        out["worst_patient_acc"] = min(float((self.model.predict(self.w, X2[p2 == p]) == y2[p2 == p]).mean())
                                       for p in np.unique(p2))
        out.update({"within_" + k: within[k] for k in ("acc", "f1", "recall", "worst_client_acc")})
        return out


def settings():
    """(suite, name, number of clients, options)"""
    out = []
    privacy = {"plain": {}, "clip_only": dict(dp_clip=1.0), "secagg": dict(secagg=True)}
    privacy.update({f"dp_s{s}": dict(dp_clip=1.0, dp_sigma=s) for s in (0.5, 1.0, 2.0, 4.0)})
    privacy["secagg_dp_s1.0"] = dict(secagg=True, dp_clip=1.0, dp_sigma=1.0)
    out += [("privacy", n, 10, kw) for n, kw in privacy.items()]

    full = dict(frac=1.0)
    aggs = ["fedavg", "median", "trimmed", "krum"]
    out += [("robustness", f"none|0|{g}", 10, dict(full, aggregator=g)) for g in aggs]
    out += [("robustness", f"{a}|{f}|{g}", 10, dict(full, attack=a, mal_frac=f, aggregator=g))
            for a in ("labelflip", "signflip") for f in (0.1, 0.2, 0.3) for g in aggs]
    for f in (0.1, 0.2, 0.3):
        atk = dict(full, attack="signflip", mal_frac=f)
        # enforced: everyone is clipped. skipped: attackers ignore it. dp_clip=1e12 keeps uniform weights.
        out += [("robustness", f"signflip|{f}|clip_enforced", 10, dict(atk, dp_clip=1.0)),
                ("robustness", f"signflip|{f}|clip_skipped", 10, dict(atk, dp_clip=1e12, honest_clip=1.0))]

    comps = {"none": {}, "q8": dict(compression="q8"), "topk10": dict(compression="topk", topk_frac=0.1),
             "topk10_q8": dict(compression="topk_q8", topk_frac=0.1),
             "topk1_q8": dict(compression="topk_q8", topk_frac=0.01)}
    out += [("comm", f"{sel}|{c}", 10, dict(kw, selection=sel, eval_every=1))
            for sel in ("random", "comm_aware") for c, kw in comps.items()]

    out += [("privacy50", n, 50, kw) for n, kw in privacy.items()]
    return out


def load_split(a):
    names = sorted((set(DS1) | set(DS2)) - PACED)
    if a.smoke:
        X, y, pid = make_synthetic(n_patients=len(names), beats=2000)
    else:
        (X, y, pid), _ = load_data("mitbih", a.data_dir, 1500)
        found = sorted({f.split(".")[0] for f in os.listdir(a.data_dir) if f.endswith(".dat")} - PACED)
        assert found == names, f"record list differs from the expected 44: {found}"
    sel = lambda recs: np.where(np.isin(pid, [i for i, n in enumerate(names) if n in recs]))[0]
    i1, i2 = sel(set(DS1)), sel(set(DS2) - SAME_SUBJECT)
    return (X[i1], y[i1], pid[i1]), (X[i2], y[i2], pid[i2])


def one_run(train, unseen, K, seed, rounds, kw, links):
    X, y, pid = train
    rng = np.random.default_rng(seed)
    parts = make_partition("dir0.5", y, pid, K, rng)
    tr, te = split_train_test(y, parts, rng)
    kw = dict(kw)
    honest = kw.pop("honest_clip", 0.0)
    cfg = FLConfig(seed=seed, rounds=rounds, **kw)
    fed = InterFederation(X, y, tr, te, cfg, links=links)
    fed.unseen, fed.clip_honest_only = unseen, honest
    r = fed.fit()
    if honest:
        r.pop("epsilon", None)
    return r, fed, tr, te


def analyse(rows, out):
    keys = ["acc", "balanced_acc", "f1", "precision", "recall", "worst_patient_acc", "within_acc", "within_f1",
            "within_recall", "epsilon", "mia_auc", "cum_total_MB", "cum_up_MB", "sim_time_s", "participation_gini",
            "rounds_to_target", "MB_to_target", "time_to_target_s", "reached_target"]
    for suite in sorted({r["suite"] for r in rows}):
        rs = [r for r in rows if r["suite"] == suite]
        have = list(dict.fromkeys(r["setting"] for r in rs))
        pairs = []
        for s in have:
            if suite.startswith("privacy"):
                pairs += [(s, "plain")] if s != "plain" else []
            elif suite == "robustness":
                atk, f, g = s.split("|")
                if g != "fedavg":
                    pairs.append((s, f"{atk}|{f}|fedavg"))
                if g == "clip_skipped":
                    pairs.append((s, f"{atk}|{f}|clip_enforced"))
            else:
                sel, c = s.split("|")
                if sel == "comm_aware":
                    pairs.append((s, f"random|{c}"))
                elif c != "none":
                    pairs.append((s, "random|none"))
        stats = [paired_test(rs, x, y, k) for x, y in pairs if x in have and y in have
                 for k in ("acc", "balanced_acc", "f1", "recall", "within_acc")]
        for k in ("acc", "balanced_acc", "f1", "recall", "within_acc"):      # Holm, per suite and metric
            group = sorted((t for t in stats if t.get("key") == k and np.isfinite(t["p_ttest"])), key=lambda t: t["p_ttest"])
            worst = 0.0
            for i, t in enumerate(group):
                worst = max(worst, min(1.0, t["p_ttest"] * (len(group) - i)))
                t["p_holm"] = worst
        write_csv(f"{out}/{suite}_summary.csv", summarise(rs, ["setting"], keys))
        if stats:
            write_csv(f"{out}/{suite}_stats.csv", stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--data-dir", default="mitdb")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--regime", default="congested", choices=["good", "congested", "rural"])
    a = ap.parse_args()
    out = "results_reruns"
    if a.smoke:
        a.seeds, a.rounds, out = 1, 2, "results_reruns_SMOKE"
    os.makedirs(out, exist_ok=True)

    cfg = dict(seeds=a.seeds, rounds=a.rounds, regime=a.regime, smoke=a.smoke)
    cfg_path, runs_path = f"{out}/config.json", f"{out}/all_runs.csv"
    if os.path.exists(cfg_path):
        assert json.load(open(cfg_path)) == cfg, f"{out} was made with other settings; rename that folder first"
    json.dump(cfg, open(cfg_path, "w"))

    rows = []
    if os.path.exists(runs_path) and not a.smoke:
        for r in csv.DictReader(open(runs_path)):
            row = {}
            for k, v in r.items():
                if k in ("suite", "setting"):
                    row[k] = v
                elif v != "":
                    row[k] = int(v) if k == "seed" else float(v)
            rows.append(row)
    done = {(r["suite"], r["setting"], r["seed"]) for r in rows}

    runpy.run_path("make_regimes.py")
    links = json.load(open(f"profiles/regime_{a.regime}.json"))
    train, unseen = load_split(a)

    todo = [(s, n, K, kw, seed) for s, n, K, kw in settings() for seed in range(a.seeds)
            if (s, n, seed) not in done]
    print(f"{len(done)} runs already saved, {len(todo)} to do", flush=True)
    start = time.time()
    for i, (suite, name, K, kw, seed) in enumerate(todo, 1):
        r, fed, tr, te = one_run(train, unseen, K, seed, a.rounds, kw, links)
        r.update(suite=suite, setting=name, seed=seed)
        X, y, _ = train
        if suite.startswith("privacy"):
            mem, non = np.concatenate(tr), np.concatenate(te)
            r["mia_auc"] = P.mia_auc(fed.model, fed.w, X[mem], y[mem], X[non], y[non], seed=seed)
        if suite == "comm":
            h = rounds_to_target(fed.hist, 0.97, key="within_acc")
            r["reached_target"] = int(h is not None)
            if h:
                r.update(rounds_to_target=h["round"], MB_to_target=h["cum_total_MB"], time_to_target_s=h["sim_time_s"])
        rows.append(r)
        write_csv(runs_path + ".tmp", rows)
        os.replace(runs_path + ".tmp", runs_path)
        hours = (time.time() - start) / i * (len(todo) - i) / 3600
        print(f"[{i}/{len(todo)}] {suite} {name} seed {seed} | about {hours:.1f} h left", flush=True)

    analyse(rows, out)
    print("ALL DONE ->", out)
    if a.smoke:
        print("SMOKE TEST ONLY: synthetic data, do not report these numbers.")


if __name__ == "__main__":
    main()
