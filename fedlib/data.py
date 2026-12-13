"""Data: MIT-BIH beat extraction (real) and a synthetic ECG-like generator (for CODE TESTING ONLY)."""
import os
import numpy as np

PACED = {"102", "104", "107", "217"}           # excluded, as is conventional
ABNORMAL = set("LRAaJSVFejE/fQ")                # every annotated beat type other than 'N'
HALF = 90                                       # 90 samples each side of R peak at 360 Hz -> 180-sample beat


def load_mitbih(data_dir="mitdb", max_beats_per_record=None, seed=0):
    """Return X (N,180) float32, y (N,) {0 normal, 1 abnormal}, pid (N,) record id index.
    Needs `pip install wfdb` and internet access to PhysioNet the first time."""
    import wfdb
    if not os.path.isdir(data_dir) or not any(f.endswith(".dat") for f in os.listdir(data_dir)):
        wfdb.dl_database("mitdb", data_dir)
    recs = sorted({f.split(".")[0] for f in os.listdir(data_dir) if f.endswith(".dat")} - PACED)
    rng = np.random.default_rng(seed)
    Xs, ys, ps = [], [], []
    for pi, rec in enumerate(recs):
        sig = wfdb.rdrecord(os.path.join(data_dir, rec)).p_signal[:, 0]
        ann = wfdb.rdann(os.path.join(data_dir, rec), "atr")
        sig = (sig - sig.mean()) / (sig.std() + 1e-8)           # per-record z-score
        xs, ysr = [], []
        for r, sym in zip(ann.sample, ann.symbol):
            if sym != "N" and sym not in ABNORMAL:
                continue
            if r - HALF < 0 or r + HALF > len(sig):
                continue
            xs.append(sig[r - HALF:r + HALF])
            ysr.append(0 if sym == "N" else 1)
        if not xs:
            continue
        xs, ysr = np.array(xs, np.float32), np.array(ysr, np.int64)
        if max_beats_per_record and len(ysr) > max_beats_per_record:
            sel = rng.choice(len(ysr), max_beats_per_record, replace=False)
            xs, ysr = xs[sel], ysr[sel]
        Xs.append(xs); ys.append(ysr); ps.append(np.full(len(ysr), pi))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ps)


def make_synthetic(n_patients=24, beats=600, seed=0):
    """Synthetic ECG-like beats with per-patient morphology shift and per-patient class prior.
    FOR SOFTWARE TESTING ONLY - results on this data must never be reported."""
    rng = np.random.default_rng(seed)
    t = np.linspace(-1, 1, 2 * HALF)
    Xs, ys, ps = [], [], []
    for p in range(n_patients):
        amp, width, off = rng.uniform(0.6, 1.6), rng.uniform(0.05, 0.12), rng.normal(0, 0.2)
        prior = rng.beta(2, 5)                                   # patient-specific abnormal rate
        y = (rng.random(beats) < prior).astype(np.int64)
        X = np.zeros((beats, 2 * HALF), np.float32)
        for i in range(beats):
            w = width * (1.25 if y[i] else 1.0) * rng.uniform(0.85, 1.15)
            qrs = amp * np.exp(-(t / w) ** 2 / 2)
            tw = (-0.5 if y[i] else 0.3) * amp * np.exp(-((t - 0.45) / 0.12) ** 2 / 2)
            X[i] = qrs + tw + off + rng.normal(0, 0.45, t.shape)
        Xs.append(X); ys.append(y); ps.append(np.full(beats, p))
    X = np.concatenate(Xs); X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
    return X.astype(np.float32), np.concatenate(ys), np.concatenate(ps)


def load_data(source="auto", data_dir="mitdb", max_beats_per_record=1500, seed=0):
    if source == "synthetic":
        return make_synthetic(seed=seed), "synthetic"
    try:
        return load_mitbih(data_dir, max_beats_per_record, seed), "mitbih"
    except Exception as e:                                      # noqa
        if source == "mitbih":
            raise
        print(f"[data] MIT-BIH unavailable ({e.__class__.__name__}); using SYNTHETIC data - code test only.")
        return make_synthetic(seed=seed), "synthetic"
