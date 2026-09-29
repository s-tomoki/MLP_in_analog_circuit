#!/usr/bin/env bash
# Phase 6 Step 2: all 4153 patterns (24 chunks, 4 parallel, 240 s per chunk) for
#   V1 (Vos 0) and M02u (Vos +max, 0, -max).
# A chunk that did not converge (timeout, "Simulation Failed", or no "Total elapsed time") is
# re-solved one pattern per .op (gmin=1e-10, 20 s per job) in <run>_fill_<chunk>.
set -uo pipefail
cd "$(dirname "$0")/../.."           # circuit/mlp-analysis
RUNS=work/p6_runs
LOG=$RUNS/step2_run.log
TMO="${TMO:-240}"
gen() { uv run --with jinja2 python phase6/src/p6_netlist.py "$@" < /dev/null > /dev/null; }
chunk_bad() {  # $1 = log file
  [ -f "$1" ] || return 0
  tr -d '\r' < "$1" | grep -q "Total elapsed time" || return 0
  tr -d '\r' < "$1" | grep -q "Simulation Failed" && return 0
  return 1
}
mkdir -p "$RUNS"
echo "=== step2 start $(date +%T)" | tee -a "$LOG"
for spec in "V1 0 vos0" "M02u 1 vosp" "M02u 0 vos0" "M02u -1 vosn"; do
  set -- $spec; cfg=$1; s=$2; lab=$3; run="${cfg}_${lab}"
  if [ -f "$RUNS/$run/wall.txt" ]; then echo "--- skip $run (done)" | tee -a "$LOG"; continue; fi
  echo "=== $run $(date +%T)" | tee -a "$LOG"
  gen --config "$cfg" --vos "$s" --all --run-name "$run" || { echo "gen failed $run"; exit 1; }
  phase6/src/p6_run.sh "$RUNS/$run" 4 "$TMO" < /dev/null 2>&1 | grep -v "^PROBLEM" | tee -a "$LOG"
  for cir in "$RUNS/$run"/chunk_*.cir; do
    ch=$(basename "$cir" .cir)
    if chunk_bad "$RUNS/$run/$ch.log"; then
      fill="${run}_fill_${ch}"
      echo "--- $ch did not converge -> $fill $(date +%T)" | tee -a "$LOG"
      gen --config "$cfg" --vos "$s" --fill-from "$run/$ch" --option gmin=1e-10 --run-name "$fill" || exit 1
      phase6/src/p6_run.sh "$RUNS/$fill" 4 20 < /dev/null 2>&1 | grep -v "^PROBLEM\|^timeout" | tee -a "$LOG"
      ok=0; n=0
      for l in "$RUNS/$fill"/chunk_*.log; do n=$((n+1)); chunk_bad "$l" || ok=$((ok+1)); done
      echo "    converged $ok/$n" | tee -a "$LOG"
    fi
  done
done
echo "=== step2 done $(date +%T)" | tee -a "$LOG"
