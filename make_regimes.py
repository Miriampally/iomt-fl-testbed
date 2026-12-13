#!/usr/bin/env python3
"""Write three heterogeneous link regimes (good / congested / rural) as profile JSONs for `run_experiments.py --links`.

  python make_regimes.py                      -> profiles/regime_good.json, regime_congested.json, regime_rural.json
  python run_experiments.py --suite comm --data mitbih --seeds 10 --rounds 50 --target-acc 0.97 \
         --links profiles/regime_congested.json --out results_comm_congested

IMPORTANT: bandwidth/RTT/loss ranges below are *assumed regimes*; compute_s_per_sample is an ASSUMED Raspberry Pi 4 value.
Replace compute_s_per_sample (and, if you have them, bandwidth/RTT/loss) with the numbers MEASURED by pi_client_benchmark.py
before reporting any time result. Regimes are fixed here in advance - do not tune them to make selection look better."""
import json, os
import numpy as np

REGIMES = {   # (bandwidth Mbit/s range, loss range, RTT ms range)
    "good":      ((20, 50), (0.0, 0.005), (5, 30)),
    "congested": ((2, 10), (0.01, 0.03), (40, 100)),
    "rural":     ((0.3, 2), (0.03, 0.08), (80, 200)),
}
COMPUTE = 1e-4        # s per training sample per epoch (ASSUMED Pi-4 value; replace with measured)
rng = np.random.default_rng(2026)
os.makedirs("profiles", exist_ok=True)
for name, (bw, loss, rtt) in REGIMES.items():
    prof = [dict(name=f"{name}_{i:02d}",
                 bw_mbps=float(np.exp(rng.uniform(np.log(bw[0]), np.log(bw[1])))),
                 loss=float(rng.uniform(*loss)), rtt_ms=float(rng.uniform(*rtt)),
                 compute_s_per_sample=float(COMPUTE * rng.uniform(0.8, 1.25))) for i in range(10)]
    json.dump(prof, open(f"profiles/regime_{name}.json", "w"), indent=1)
    print(name, "bw range:", round(min(p["bw_mbps"] for p in prof), 2), "-", round(max(p["bw_mbps"] for p in prof), 2), "Mbit/s")
