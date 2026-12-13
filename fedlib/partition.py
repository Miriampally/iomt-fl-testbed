"""Client partitioners + heterogeneity metrics + per-client train/test split."""
import numpy as np


def iid(y, pid, K, rng):
    return [a for a in np.array_split(rng.permutation(len(y)), K)]


def patient(y, pid, K, rng):
    """Group whole patient records into K clients (round-robin over shuffled records)."""
    recs = rng.permutation(np.unique(pid))
    if K > len(recs):
        raise ValueError(f"only {len(recs)} patient records for K={K}; use dirichlet partitioning instead")
    groups = [[] for _ in range(K)]
    for i, r in enumerate(recs):
        groups[i % K].append(r)
    return [np.where(np.isin(pid, g))[0] for g in groups]


def dirichlet(y, pid, K, rng, alpha=0.5, min_size=40):
    """Label-skew partition: for every class, split its samples across clients ~ Dir(alpha)."""
    classes = np.unique(y)
    while True:
        parts = [[] for _ in range(K)]
        for c in classes:
            idx = rng.permutation(np.where(y == c)[0])
            p = rng.dirichlet(alpha * np.ones(K))
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.array(p) for p in parts]


def make_partition(kind, y, pid, K, rng):
    if kind == "iid":
        return iid(y, pid, K, rng)
    if kind == "patient":
        return patient(y, pid, K, rng)
    if kind.startswith("dir"):
        return dirichlet(y, pid, K, rng, alpha=float(kind[3:]))
    raise ValueError(kind)


def label_skew(y, parts):
    """Mean pairwise Hellinger distance between client label distributions (0 = identical, 1 = disjoint)."""
    P = np.array([np.bincount(y[p], minlength=2) / max(1, len(p)) for p in parts])
    d = []
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            d.append(np.sqrt(0.5 * ((np.sqrt(P[i]) - np.sqrt(P[j])) ** 2).sum()))
    return float(np.mean(d))


def split_train_test(y, parts, rng, test_frac=0.2):
    tr, te = [], []
    for p in parts:
        p = rng.permutation(p)
        n_te = max(5, int(len(p) * test_frac))
        te.append(p[:n_te]); tr.append(p[n_te:])
    return tr, te
