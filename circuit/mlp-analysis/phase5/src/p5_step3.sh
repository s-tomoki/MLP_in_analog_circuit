#!/usr/bin/env bash
# Phase 5 Step 3: {N43v, N43u, M02u} x Vos +/-max on the common 100 patterns (X2, noD1, +5/-0.5 V).
#  1) .op + .step (100 patterns in one chunk), 4 configs in parallel (1 LTspice each);
#  2) configs that did not finish (timeout, or "Simulation Failed", or no "Total elapsed time"):
#     one plain .op per pattern, gmin=1e-10, 20 s per job, 4 parallel, one config at a time.
# Timeouts per config in TMO_<config> (seconds).
set -uo pipefail
cd "$(dirname "$0")/../.."           # circuit/mlp-analysis
RUNS=work/p5_runs
LOG=$RUNS/step3_run.log
CONFIGS="${CONFIGS:-N43v N43u M02u}"
gen() { uv run --with jinja2 python phase5/src/p5_netlist.py "$@" < /dev/null > /dev/null; }
failed() {  # run dir -> exit 0 if any chunk did not converge
  local d="$1"
  awk -F, 'NR>1 && $4!=0' "$d/timing.csv" | grep -q . && return 0
  for l in "$d"/chunk_*.log; do
    tr -d '\r' < "$l" | grep -q "Total elapsed time" || return 0
    tr -d '\r' < "$l" | grep -q "Simulation Failed" && return 0
  done
  return 1
}
echo "=== step3 start $(date +%T)" | tee -a "$LOG"
jobs_file=$RUNS/.step3_jobs
: > "$jobs_file"
for cfg in $CONFIGS; do
  tv="TMO_${cfg}"; TMO="${!tv:-600}"
  for s in 1 -1; do
    lab=$([ "$s" = 1 ] && echo vosp || echo vosn)
    run="${cfg}_${lab}"
    gen --config "$cfg" --vos "$s" --run-name "$run" || { echo "gen failed $run"; exit 1; }
    echo "$RUNS/$run $TMO $cfg $s" >> "$jobs_file"
  done
done
xargs -P 4 -L 1 bash -c 'phase5/src/p5_run.sh "$0" 1 "$1" < /dev/null > "$0/run.out" 2>&1' < "$jobs_file"
while read -r dir tmo cfg s <&3; do
  st=ok; failed "$dir" && st=FAILED
  echo "$(basename "$dir") step: $st $(cat "$dir/wall.txt") $(cat "$dir/leftover.log" 2>/dev/null)" | tee -a "$LOG"
done 3< "$jobs_file"
while read -r dir tmo cfg s <&3; do
  if failed "$dir"; then
    lab=$([ "$s" = 1 ] && echo vosp || echo vosn)
    sub="${cfg}sub_${lab}"
    echo "--- fallback $sub $(date +%T)" | tee -a "$LOG"
    gen --config "$cfg" --vos "$s" --per-pattern --option gmin=1e-10 --run-name "$sub" || exit 1
    phase5/src/p5_run.sh "$RUNS/$sub" 4 20 < /dev/null 2>&1 | grep -v "^PROBLEM\|^timeout" | tee -a "$LOG"
    ok=0; for l in "$RUNS/$sub"/chunk_*.log; do
      tr -d '\r' < "$l" | grep -q "Total elapsed time" && ! tr -d '\r' < "$l" | grep -q "Simulation Failed" && ok=$((ok+1))
    done
    echo "    converged $ok/100" | tee -a "$LOG"
    [ -f "$RUNS/$sub/leftover.log" ] && tee -a "$LOG" < "$RUNS/$sub/leftover.log"
  fi
done 3< "$jobs_file"
echo "=== step3 done $(date +%T)" | tee -a "$LOG"
