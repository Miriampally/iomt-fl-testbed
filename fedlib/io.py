import csv, os
import numpy as np
from scipy import stats


def write_csv(path, rows):
    keys = sorted({k for r in rows for k in r})
    lead = [k for k in ("suite", "setting", "seed") if k in keys]
    keys = lead + [k for k in keys if k not in lead]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def summarise(rows, group_keys, value_keys):
    """mean +- std over seeds for each setting."""
    out, groups = [], {}
    for r in rows:
        groups.setdefault(tuple(r[g] for g in group_keys), []).append(r)
    for g, rs in groups.items():
        row = dict(zip(group_keys, g)); row["n_seeds"] = len(rs)
        for v in value_keys:
            xs = np.array([r[v] for r in rs if r.get(v) is not None and np.isfinite(r[v])], float)
            if len(xs):
                row[v + "_mean"] = float(xs.mean()); row[v + "_std"] = float(xs.std(ddof=1)) if len(xs) > 1 else 0.0
        out.append(row)
    return out


def paired_test(rows, setting_a, setting_b, key="acc"):
    """Paired t-test + Wilcoxon between two settings matched by seed."""
    A = {r["seed"]: r[key] for r in rows if r["setting"] == setting_a}
    B = {r["seed"]: r[key] for r in rows if r["setting"] == setting_b}
    s = sorted(set(A) & set(B))
    if len(s) < 3:
        return dict(a=setting_a, b=setting_b, n=len(s))
    a, b = np.array([A[i] for i in s]), np.array([B[i] for i in s])
    d = a - b
    t = stats.ttest_rel(a, b)
    try:
        w = stats.wilcoxon(a, b).pvalue
    except ValueError:
        w = float("nan")
    return dict(a=setting_a, b=setting_b, key=key, n=len(s), mean_diff=float(d.mean()),
                cohen_dz=float(d.mean() / (d.std(ddof=1) + 1e-12)), p_ttest=float(t.pvalue), p_wilcoxon=float(w))
