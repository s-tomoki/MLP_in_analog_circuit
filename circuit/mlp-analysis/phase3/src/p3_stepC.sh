#!/usr/bin/env bash
# Phase 3 Step C: 3 ICs x X0..X3 x Vos +/-max, full patterns, .op + .step (24 chunks, 4 parallel).
# If any chunk of a run times out, the remaining chunks of that run are skipped
# (ABORT_ON_TIMEOUT=1) and the fallback is applied automatically: a pattern subset
# (SUBSET="TOP RAND SEED", default "50 50 0" = 100 patterns nested in the Phase 2 1000-pattern
# set), one plain .op per pattern, gmin=1e-10, 20 s per job.
# Runs that are already complete are skipped, so the script can be restarted.
#
# usage: phase3/src/p3_stepC.sh "<IC list>" "<cond list>"   (timeouts per IC in TMO_<IC> env vars)
set -uo pipefail
cd "$(dirname "$0")/../.."           # circuit/mlp-analysis
ICS="${1:-NJU7032 NJU7062 MCP6002}"
CONDS="${2:-X0 X1 X2 X3}"
SUBSET="${SUBSET:-50 50 0}"
RUNS=work/p3_runs
LOG=$RUNS/stepC_run.log

gen() { uv run --with jinja2 python phase3/src/p3_netlist.py "$@" > /dev/null; }
state() {  # full | aborted | none
  local d="$RUNS/$1"
  [ -f "$d/wall.txt" ] && [ -f "$d/timing.csv" ] || { echo none; return; }
  if awk -F, 'NR>1 && $4!=0' "$d/timing.csv" | grep -q .; then echo aborted; else echo full; fi
}
for ic in $ICS; do
  tmo_var="TMO_${ic}"; TMO="${!tmo_var:-600}"
  for cond in $CONDS; do
    for s in 1 -1; do
      lab=$([ "$s" = 1 ] && echo vosp || echo vosn)
      run="${ic}_${cond}_${lab}"
      sub="${ic}sub_${cond}_${lab}"
      st=$(state "$run")
      if [ "$st" = full ]; then echo "--- skip $run (complete)" | tee -a "$LOG"; continue; fi
      if [ "$st" = none ]; then
        echo "=== $run $(date +%T) timeout=${TMO}s" | tee -a "$LOG"
        gen --config "$ic" --cond "$cond" --vos "$s" --chunks 24 || { echo "gen failed: $run" | tee -a "$LOG"; exit 1; }
        ABORT_ON_TIMEOUT=1 phase3/src/p3_run.sh "$RUNS/$run" 4 "$TMO" 2>&1 | grep -v "^PROBLEM" | tee -a "$LOG"
        st=$(state "$run")
      fi
      if [ "$st" = aborted ]; then
        if [ -f "$RUNS/$sub/wall.txt" ]; then echo "--- skip $sub (complete)" | tee -a "$LOG"; continue; fi
        echo "--- not converged -> fallback $sub (subset $SUBSET) $(date +%T)" | tee -a "$LOG"
        # shellcheck disable=SC2086
        gen --config "$ic" --cond "$cond" --vos "$s" --subset $SUBSET --option gmin=1e-10 \
            --run-name "$sub" || exit 1
        ABORT_ON_TIMEOUT=0 phase3/src/p3_run.sh "$RUNS/$sub" 4 20 2>&1 \
          | grep -v "^PROBLEM\|^timeout" | tee -a "$LOG"
        n=$(ls "$RUNS/$sub"/chunk_*.cir | wc -l)
        echo "    converged $(grep -l 'Total elapsed time' "$RUNS/$sub"/chunk_*.log | wc -l)/$n" | tee -a "$LOG"
      fi
    done
  done
done
echo "=== stepC done $(date +%T)" | tee -a "$LOG"
