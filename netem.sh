#!/usr/bin/env bash
# Impose WAN impairments on a Pi's uplink for the "real network conditions" experiments (needs root, iproute2).
#   sudo ./netem.sh on  eth0 rate_mbit delay_ms jitter_ms loss_pct     e.g.  sudo ./netem.sh on wlan0 5 60 20 2
#   sudo ./netem.sh off eth0
# Suggested grid (state it in the paper): good(50,10,2,0) | congested(5,60,20,2) | rural/cellular(1,120,40,5)
set -euo pipefail
case "${1:-}" in
  on)  IF=$2; tc qdisc replace dev "$IF" root netem rate "${3}mbit" delay "${4}ms" "${5}ms" loss "${6}%"; tc qdisc show dev "$IF";;
  off) tc qdisc del dev "$2" root 2>/dev/null || true; echo "netem removed from $2";;
  *) sed -n '2,5p' "$0"; exit 1;;
esac
