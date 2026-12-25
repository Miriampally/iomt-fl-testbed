#!/usr/bin/env python3
"""Inter-patient evaluation (de Chazal DS1/DS2 split). Put in the repository root.

Each model is trained on DS1 only and scored twice:
  within : held-out beats of the DS1 training patients (as in the current paper)
  inter  : all beats of the unseen DS2 patients
Record 202 is dropped from DS2 because it is the same subject as record 201 in DS1.

    python run_interpatient.py --smoke          # synthetic data, software check only
    python run_interpatient.py                  # real MIT-BIH, 10 seeds, 50 rounds
"""
import argparse, os
import numpy as np
from fedlib.data import load_data, make_synthetic, PACED
from fedlib.partition import make_partition, split_train_test, label_skew
from fedlib.fl import Federation, FLConfig
from fedlib.model import MLP, local_train, metrics
from fedlib.io import write_csv, summarise

DS1 = "101 106 108 109 112 114 115 116 118 119 122 124 201 203 205 207 208 209 215 220 223 230".split()
DS2 = "100 103 105 111 113 117 121 123 200 202 210 212 213 214 219 221 222 228 231 232 233 234".split()
SAME_SUBJECT = {"202"}


def score(model, w, X, y):
    m = metrics(y, model.predict(w, X))
    spec = m["tn"] / max(1, m["tn"] + m["fp"])
    m["balanced_acc"] = (m["recall"] + spec) / 2
    m["always_normal_acc"] = float((y == 0).mean())
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--data-dir", default="mitdb")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--out", default="results_interpatient")
    a = ap.parse_args()

    names = sorted((set(DS1) | set(DS2)) - PACED)
    if a.smoke:
        a.seeds, a.rounds = 2, 5
        X, y, pid = make_synthetic(n_patients=len(names), beats=200)
    else:
        (X, y, pid), _ = load_data("mitbih", a.data_dir, 1500)
        found = sorted({f.split(".")[0] for f in os.listdir(a.data_dir) if f.endswith(".dat")} - PACED)
        assert found == names, f"record list differs from the expected 44: {found}"

    ids = lambda recs: [i for i, n in enumerate(names) if n in recs]
    train_pool = np.where(np.isin(pid, ids(set(DS1))))[0]
    test_pool = np.where(np.isin(pid, ids(set(DS2) - SAME_SUBJECT)))[0]
    X1, y1, p1 = X[train_pool], y[train_pool], pid[train_pool]
    X2, y2 = X[test_pool], y[test_pool]
    assert not set(p1) & set(pid[test_pool])
    print(f"DS1 beats {len(y1)} ({y1.mean():.1%} abnormal) | DS2 beats {len(y2)} ({y2.mean():.1%} abnormal)")

    os.makedirs(a.out, exist_ok=True)
    rows = []
    for kind in ["iid", "patient", "dir0.5", "dir0.1"]:
        for s in range(a.seeds):
            rng = np.random.default_rng(s)
            parts = make_partition(kind, y1, p1, 10, rng)
            tr, te = split_train_test(y1, parts, rng)
            held = np.concatenate(te)

            fed = Federation(X1, y1, tr, te, FLConfig(seed=s, rounds=a.rounds, frac=0.5))
            fed.fit()

            model = MLP(X.shape[1])
            crng = np.random.default_rng(s)
            allidx = np.concatenate(tr)
            wc, _ = local_train(model, model.init_params(crng), X1[allidx], y1[allidx], a.rounds, 32, 0.05, crng)

            for algo, w in [("fedavg", fed.w), ("centralised", wc)]:
                for ev, (Xe, ye) in {"within": (X1[held], y1[held]), "inter": (X2, y2)}.items():
                    rows.append(dict(partition=kind, algo=algo, eval=ev, seed=s,
                                     skew=label_skew(y1, parts), **score(model, w, Xe, ye)))
            write_csv(f"{a.out}/interpatient_runs.csv", rows)
            print(kind, "seed", s, "done", flush=True)

    keys = ["acc", "balanced_acc", "f1", "precision", "recall", "always_normal_acc", "skew"]
    write_csv(f"{a.out}/interpatient_summary.csv", summarise(rows, ["partition", "algo", "eval"], keys))
    if a.smoke:
        print("SMOKE TEST ONLY: synthetic data, do not report these numbers.")


if __name__ == "__main__":
    main()
