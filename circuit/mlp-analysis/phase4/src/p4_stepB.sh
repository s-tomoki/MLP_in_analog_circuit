#!/usr/bin/env bash
# Phase 4 Step B: 3 ICs x X0..X3 x Vos +/-max on the Phase 3 common 100 patterns (D1 removed).
#  1) .op + .step (100 patterns in one chunk) for all 24 configs, 4 configs in parallel
#     (each config = 1 LTspice process) with a per-IC timeout (TMO_<IC>, from Step A x ratio x 3);
#  2) configs that timed out: fallback = one plain .op per pattern, gmin=1e-10, 20 s per job,
#     one config at a time with 4 parallel jobs. At most 4 LTspice processes at any time.
set -uo pipefail
cd "$(dirname "$0")/../.."           # circuit/mlp-analysis
RUNS=work/p4_runs
LOG=$RUNS/stepB_run.log
ICS="${ICS:-NJU7032 NJU7062 MCP6002}"
gen() { uv run --with jinja2 python phase4/src/p4_netlist.py "$@" > /dev/null; }

echo "=== stepB start $(date +%T)" | tee -a "$LOG"
jobs_file=$RUNS/.stepB_jobs
if [ "${FALLBACK_ONLY:-0}" != 1 ]; then
: > "$jobs_file"
for ic in $ICS; do
  tmo_var="TMO_${ic}"; TMO="${!tmo_var:-600}"
  for cond in X0 X1 X2 X3; do
    for s in 1 -1; do
      lab=$([ "$s" = 1 ] && echo vosp || echo vosn)
      run="${ic}_${cond}_${lab}"
      gen --config "$ic" --cond "$cond" --vos "$s" --run-name "$run" || { echo "gen failed $run"; exit 1; }
      echo "$RUNS/$run $TMO" >> "$jobs_file"
    done
  done
done
# phase 1: .step, 4 configs in parallel (1 LTspice each)
xargs -P 4 -L 1 bash -c 'phase4/src/p4_run.sh "$0" 1 "$1" > "$0/run.out" 2>&1' < "$jobs_file"
while read -r dir tmo <&3; do
  rc=$(awk -F, 'NR>1 {print $4}' "$dir/timing.csv" | tr '\n' ' ')
  echo "$(basename "$dir") step: rc=$rc $(cat "$dir/wall.txt") $(cat "$dir/leftover.log" 2>/dev/null)" | tee -a "$LOG"
done 3< "$jobs_file"
fi
# phase 2: fallback for configs that did not finish (stdin of the loop is fd 3, so commands
# inside cannot consume the job list; configs whose fallback already finished are skipped)
while read -r dir tmo <&3; do
  if awk -F, 'NR>1 && $4!=0' "$dir/timing.csv" | grep -q .; then
    run=$(basename "$dir"); ic=${run%%_*}; rest=${run#*_}; cond=${rest%%_*}; lab=${rest#*_}
    s=$([ "$lab" = vosp ] && echo 1 || echo -1)
    sub="${ic}sub_${cond}_${lab}"
    if [ -f "$RUNS/$sub/wall.txt" ]; then echo "--- skip $sub (done)" | tee -a "$LOG"; continue; fi
    echo "--- fallback $sub $(date +%T)" | tee -a "$LOG"
    gen --config "$ic" --cond "$cond" --vos "$s" --per-pattern --option gmin=1e-10 --run-name "$sub" < /dev/null || exit 1
    phase4/src/p4_run.sh "$RUNS/$sub" 4 20 < /dev/null 2>&1 | grep -v "^PROBLEM\|^timeout" | tee -a "$LOG"
    echo "    converged $(grep -l 'Total elapsed time' "$RUNS/$sub"/chunk_*.log | wc -l)/100" | tee -a "$LOG"
    [ -f "$RUNS/$sub/leftover.log" ] && cat "$RUNS/$sub/leftover.log" | tee -a "$LOG"
  fi
done 3< "$jobs_file"
echo "=== stepB done $(date +%T)" | tee -a "$LOG"
