# Results

All runs: real MIT-BIH data, 10 seeds, 50 rounds, K = 10 clients unless stated.

| Files | What they are |
|---|---|
| heterogeneity_*.csv, fig_heterogeneity.png | Table 4 |
| privacy_*.csv, fig_privacy_utility.png | Table 5 (K = 10, Dirichlet 0.5) |
| privacy_*_k50.csv | Larger-federation DP run (K = 50) |
| robustness_krum2_*.csv | Multi-Krum with assumed f = 2 (corrected). Use these for Krum. |
| robustness_*.csv | FedAvg, median, trimmed mean. Their Krum rows used the true attacker count and are superseded by robustness_krum2. |
| robustness_merged_runs.csv, robustness_stats_final.csv | Merged data and tests used for Table 6 and Fig. 4 |
| fig_robustness_final.png | Fig. 4 |
| comm_*.csv (no suffix) | Selection x compression, default simulated links, target 90% |
| comm_*_good / _congested / _rural | Same, three simulated link regimes, target 97% (Table 7) |
| fig_comm_tradeoff.png | Fig. 5 |

Simulated link and compute profiles are assumed, not measured on the Raspberry Pis.
