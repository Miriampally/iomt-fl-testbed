#!/usr/bin/env python3
"""Do beat-to-beat (RR) intervals help on unseen patients? Decided on DS1 only; DS2 is never read.

Needs run_interpatient.py in the same folder. 5-fold cross-validation over the DS1 patients:
each fold is predicted by a model trained on the other patients. Run the same command to resume.

    python run_rr_test.py
"""
import argparse, csv, os, time
import numpy as np
from run_interpatient import DS1
from fedlib.data import load_mitbih, PACED, ABNORMAL, HALF
from fedlib.partition import make_partition, split_train_test
from fedlib.fl import Federation, FLConfig
from fedlib.model import MLP, local_train
from fedlib.io import write_csv


def load_with_rr(data_dir):
    """Same beats as load_mitbih (cap 1500, seed 0) plus four RR features and the record name per beat."""
    import wfdb
    X, y, pid = load_mitbih(data_dir, 1500, 0)
    recs = sorted({f.split(".")[0] for f in os.listdir(data_dir) if f.endswith(".dat")} - PACED)
    rng = np.random.default_rng(0)
    R, names = [], []
    for rec in recs:
        length = wfdb.rdrecord(os.path.join(data_dir, rec)).p_signal.shape[0]
        ann = wfdb.rdann(os.path.join(data_dir, rec), "atr")
        pos = np.array([r for r, s in zip(ann.sample, ann.symbol) if s == "N" or s in ABNORMAL], float)
        rr = np.diff(pos)
        pre, post = np.r_[rr[0], rr], np.r_[rr, rr[-1]]
        mean = rr.mean()                                  # whole-record mean (offline use)
        local = np.array([pre[max(0, i - 9):i + 1].mean() for i in range(len(pre))])
        feats = np.stack([pre / mean - 1, post / mean - 1, local / mean - 1, pre / local - 1], 1)
        feats = np.clip(feats, -2, 2)[(pos - HALF >= 0) & (pos + HALF <= length)]
        if len(feats) > 1500:
            feats = feats[rng.choice(len(feats), 1500, replace=False)]
        if len(feats):
            R.append(feats)
            names += [rec] * len(feats)
    R = np.concatenate(R).astype(np.float32)
    assert len(R) == len(y), "RR features do not line up with the beats"
    return X, y, pid, R, np.array(names)


def predict(method, X, y, pid, train, val, seed):
    Xt, yt, pt = X[train], y[train], pid[train]
    rng = np.random.default_rng(seed)
    if method == "centralised":
        model = MLP(X.shape[1])
        w, _ = local_train(model, model.init_params(rng), Xt, yt, 50, 32, 0.05, rng)
    else:
        parts = make_partition(method, yt, pt, 10, rng)
        tr, te = split_train_test(yt, parts, rng)
        fed = Federation(Xt, yt, tr, te, FLConfig(seed=seed, rounds=50, frac=0.5, eval_every=50))
        fed.fit()
        model, w = fed.model, fed.w
    return model.predict(w, X[val])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="mitdb")
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    out = "results_rr"
    os.makedirs(out, exist_ok=True)
    X, y, pid, R, names = load_with_rr(a.data_dir)
    feats = {"waveform": X, "waveform+RR": np.concatenate([X, R], 1)}

    path = f"{out}/folds.csv"
    rows = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    done = {(r["method"], r["input"], int(r["seed"]), int(r["fold"])) for r in rows}
    todo = [(m, f, s, k) for s in range(a.seeds) for k in range(5)
            for m in ("centralised", "patient", "dir0.5") for f in feats if (m, f, s, k) not in done]
    start = time.time()
    for i, (m, f, s, k) in enumerate(todo, 1):
        folds = np.array_split(np.random.default_rng(100 + s).permutation(DS1), 5)
        ds1 = np.isin(names, DS1)
        val = np.where(np.isin(names, folds[k]))[0]
        train = np.where(ds1 & ~np.isin(names, folds[k]))[0]
        p, t = predict(m, feats[f], y, pid, train, val, s), y[val]
        rows.append(dict(method=m, input=f, seed=s, fold=k,
                         tp=int(((p == 1) & (t == 1)).sum()), fp=int(((p == 1) & (t == 0)).sum()),
                         tn=int(((p == 0) & (t == 0)).sum()), fn=int(((p == 0) & (t == 1)).sum())))
        write_csv(path, rows)
        print(f"[{i}/{len(todo)}] {m} {f} seed {s} fold {k} | about "
              f"{(time.time() - start) / i * (len(todo) - i) / 60:.0f} min left", flush=True)

    summary = []
    for m in ("centralised", "patient", "dir0.5"):
        res = {}
        for f in feats:
            per_seed = []
            for s in range(a.seeds):
                c = {k: sum(int(r[k]) for r in rows if (r["method"], r["input"], int(r["seed"])) == (m, f, s))
                     for k in ("tp", "fp", "tn", "fn")}
                rec = c["tp"] / max(1, c["tp"] + c["fn"])
                spec = c["tn"] / max(1, c["tn"] + c["fp"])
                prec = c["tp"] / max(1, c["tp"] + c["fp"])
                per_seed.append([(rec + spec) / 2, 2 * prec * rec / max(1e-9, prec + rec), rec])
            res[f] = np.array(per_seed) * 100
            summary.append(dict(method=m, input=f, balanced_acc=round(res[f][:, 0].mean(), 1),
                                f1=round(res[f][:, 1].mean(), 1), recall=round(res[f][:, 2].mean(), 1)))
        gain = res["waveform+RR"][:, 0] - res["waveform"][:, 0]
        print(f"{m}: balanced accuracy gain {gain.mean():+.1f} points, seeds improved {(gain > 0).sum()}/{a.seeds}")
    write_csv(f"{out}/summary.csv", summary)
    for r in summary:
        print(r)
    print("ALL DONE ->", out)


if __name__ == "__main__":
    main()
