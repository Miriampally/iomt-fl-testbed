#!/usr/bin/env python3
"""Run ON each Raspberry Pi (and the server) to turn the simulator's assumed device/link numbers into MEASURED ones.

  # 1) on the aggregation server:   python pi_client_benchmark.py serve --port 5201
  # 2) on each Pi:                  python pi_client_benchmark.py profile --server <server-ip>:5201 --data-dir mitdb \
  #                                         --name pi01 --out profiles/pi01.json
  # 3) on the laptop/server:        python merge_profiles.py profiles/*.json > profiles.json
  # 4) re-run any suite with measured links:  python run_experiments.py --links profiles.json ...

The profile records: local-training time per sample (compute_s_per_sample), peak RSS, uplink throughput, loss-free RTT,
and the on-wire payload size of each compression scheme. Use `netem.sh` to impose realistic loss/latency/bandwidth
while profiling so that the bandwidth/loss entries describe the *impaired* link the experiment is about."""
import argparse, json, resource, socket, struct, sys, time, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fedlib.model import MLP, local_train
from fedlib.fl import compress, FLConfig


def serve(port):
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("", port)); s.listen(8)
    print("probe server on", port)
    while True:
        c, _ = s.accept()
        with c:
            mode = c.recv(1)
            if mode == b"P":                       # ping-pong for RTT
                while True:
                    b = c.recv(1)
                    if not b: break
                    c.sendall(b)
            else:                                  # bulk upload for throughput
                n = struct.unpack("!Q", c.recv(8))[0]; got = 0
                while got < n:
                    chunk = c.recv(65536)
                    if not chunk: break
                    got += len(chunk)
                c.sendall(b"K")


def probe_link(host, port, mb=4, pings=50):
    s = socket.create_connection((host, port)); s.sendall(b"P"); rtts = []
    for _ in range(pings):
        t = time.perf_counter(); s.sendall(b"x"); s.recv(1); rtts.append((time.perf_counter() - t) * 1e3)
    s.close()
    s = socket.create_connection((host, port)); n = mb * 1_000_000
    s.sendall(b"B" + struct.pack("!Q", n)); t = time.perf_counter()
    s.sendall(os.urandom(n)); s.recv(1); dt = time.perf_counter() - t; s.close()
    return dict(bw_mbps=n * 8 / dt / 1e6, rtt_ms=float(np.median(rtts)), rtt_p95_ms=float(np.percentile(rtts, 95)))


def profile(a):
    from fedlib.data import load_data
    (X, y, pid), src = load_data(a.data, a.data_dir, a.max_beats)
    m = MLP(X.shape[1]); rng = np.random.default_rng(0); w = m.init_params(rng)
    idx = rng.choice(len(y), min(a.samples, len(y)), replace=False)
    t = time.perf_counter(); local_train(m, w, X[idx], y[idx], a.epochs, 32, 0.05, rng); dt = time.perf_counter() - t
    prof = dict(name=a.name, data_source=src, compute_s_per_sample=dt / (len(idx) * a.epochs),
                peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, n_params=m.size)
    d = rng.normal(size=m.size).astype(np.float32)
    prof["payload_bytes"] = {c: compress(d, None, FLConfig(compression=c, topk_frac=0.1))[2] for c in ["none", "q8", "topk", "topk_q8"]}
    if a.server:
        host, port = a.server.split(":"); prof.update(probe_link(host, int(port)))
        prof["loss"] = a.loss                      # set to the netem loss you configured (probe is TCP, hides loss)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(prof, open(a.out, "w"), indent=1); print(json.dumps(prof, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve"); s.add_argument("--port", type=int, default=5201)
    p = sub.add_parser("profile")
    p.add_argument("--server"); p.add_argument("--name", default=socket.gethostname()); p.add_argument("--out", default="profile.json")
    p.add_argument("--data", default="auto"); p.add_argument("--data-dir", default="mitdb"); p.add_argument("--max-beats", type=int, default=1500)
    p.add_argument("--samples", type=int, default=1500); p.add_argument("--epochs", type=int, default=2); p.add_argument("--loss", type=float, default=0.0)
    a = ap.parse_args()
    serve(a.port) if a.cmd == "serve" else profile(a)
