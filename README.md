# Federated IoMT testbed - experiment kit for the revision

Answers the review of IOT-D-26-02693: (1) realistic non-IID, (2) *measured* privacy/security, (3) a real technical
contribution (communication-aware client selection + update compression), (4) statistical testing.
Pure NumPy (+SciPy/Matplotlib) so it also runs on a Raspberry Pi. `wfdb` is needed only for real MIT-BIH data.

## Quick start
    pip install -r requirements.txt
    python tests/test_core.py                                   # 8 correctness tests, ~10 s
    python run_experiments.py --suite all --data synthetic --quick   # SOFTWARE SMOKE TEST ONLY (~2 min)
    python run_experiments.py --suite all --data mitbih --seeds 10 --rounds 50 --out results   # the real run

`--data mitbih` downloads MIT-BIH from PhysioNet on first use (needs internet). Without `--data mitbih`, `auto` falls back
to synthetic beats if the download fails - **results on synthetic data must never be reported**; `results/run_config.json`
records the data source.

## Reproducing the paper
Run from the repository root (about 3 h per suite on a Core i3 laptop for 10 seeds; use `--quick` for a smoke test).

    python run_experiments.py --suite heterogeneity --data mitbih --seeds 10 --rounds 50 --out results
    python run_experiments.py --suite privacy       --data mitbih --seeds 10 --rounds 50 --out results
    python run_experiments.py --suite robustness    --data mitbih --seeds 10 --rounds 50 --out results
    python run_experiments.py --suite comm          --data mitbih --seeds 10 --rounds 50 --out results
    python make_regimes.py                           # writes profiles/regime_{good,congested,rural}.json
    python run_experiments.py --suite comm --data mitbih --seeds 10 --rounds 50 --target-acc 0.97 \
           --links profiles/regime_congested.json --out results_comm_congested
    python run_experiments.py --suite privacy --data mitbih --seeds 10 --rounds 50 --clients 50 --partition dir0.5 --out results_k50

| Output                                                  | Paper item |
|---------------------------------------------------------|------------|
| heterogeneity_summary.csv / _stats.csv / fig_heterogeneity.png | Table 4, Fig. 2 |
| privacy_summary.csv / _stats.csv / fig_privacy_utility.png     | Table 5, Fig. 3, K = 50 run |
| robustness_summary.csv / _stats.csv / fig_robustness.png       | Table 6, Fig. 4 |
| comm_summary.csv / _stats.csv / fig_comm_tradeoff.png          | Table 7, Fig. 5 |
| *_runs.csv                                                     | one row per (setting, seed) |

Link and compute profiles in the simulated sweeps are assumed (`make_regimes.py`: compute 1e-4 s/sample) unless you
supply profiles measured with `pi_client_benchmark.py` and `merge_profiles.py` via `--links`.

## What is implemented
- Partitions: `iid`, `patient` (records -> clients), `dir<alpha>` label skew (`dir0.5`, `dir0.1`); heterogeneity is *measured*
  (mean pairwise Hellinger distance of client label distributions, column `skew`).
- Algorithms: FedAvg, FedProx; baselines: centralised, edge-only (same total epochs).
- Privacy: L2 clipping + Gaussian noise (client-level DP-FedAvg) with an RDP accountant (`epsilon`, delta=1e-5);
  pairwise-mask **secure aggregation** (exact; unit-tested); loss-threshold **membership-inference** AUC (0.5 = no leakage).
- Security: label-flip, sign-flip, noise-injection clients x {FedAvg, coordinate median, trimmed mean, multi-Krum}.
- Communication: int8 quantisation, top-k sparsification with error feedback, and **communication-aware client selection**
  (utility/latency score + exploration + age term for fairness). Bytes and simulated round time are logged per run.
- Device realism: `pi_client_benchmark.py` measures compute time, memory, payload size and link throughput/RTT on each Pi;
  `merge_profiles.py` -> `run_experiments.py --links profiles.json`; `netem.sh` imposes loss/latency/bandwidth limits.

## Caveats you must state in the paper (they are real)
1. **Model:** the kit uses a 180-64-2 MLP on 180-sample beats. If your published numbers came from another network, either
   re-run *all* tables with this kit or plug your model into `fedlib/model.py` (needs `loss_grad`, `predict`, flat params).
2. **Secure aggregation** here is simulated pairwise masking without dropout recovery; it is incompatible with robust
   aggregators and sparse/quantised uploads (the code raises). Report that trade-off; do not claim both at once.
3. **DP accountant** assumes Poisson client sampling; fixed-size sampling is an approximation (exact for `frac=1.0`).
   DP here protects against an honest-but-curious *server/observer of the aggregate*, client-level; it is not a deployed TLS/HE system.
4. Simulation sweeps give statistical power; also run a **hardware subset** (e.g. 3 seeds, 10 Pis, `--links` from measured
   profiles) and label which numbers are simulated vs. physical, as the paper already promises.
5. Time-to-target uses a *simulated* synchronous round clock built from the link profile (measured if `--links` is given).
6. The `noise` attack is weak at its default scale; label-flip and sign-flip are the primary attacks. Add stronger
   adaptive attacks if you claim robustness beyond these.
7. Test run time: the quick smoke test (3 seeds x 15 rounds, synthetic) takes ~2 min; the full defaults
   (10 seeds x 50 rounds, ~1,500 beats/record) are ~30x larger - run on a laptop/server, not on the Pis.
## Inter-patient experiments (train DS1, test DS2)

python run_interpatient.py       # heterogeneity
python run_interpatient_all.py   # privacy, poisoning, communication
python run_rr_test.py            # RR-interval test, DS1 only

Results are in results_interpatient/, results_reruns/ and results_rr/.
