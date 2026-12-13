#!/usr/bin/env python3
"""Merge per-device profile JSONs into the list consumed by run_experiments.py --links"""
import json, sys
print(json.dumps([{k: v for k, v in json.load(open(p)).items() if k in ("name", "bw_mbps", "loss", "rtt_ms", "compute_s_per_sample")} for p in sys.argv[1:]], indent=1))
