#!/usr/bin/env bash
# Phase 4 copy of phase3/src/p3_run.sh. Process management hardened after the Phase 3 incident
# (WSL interop error `UtilAcceptVsock` left a timed-out LTspice.exe running for 3.5 h):
#  - timeouts kill the Windows process tree by PID with `taskkill /F /T` (PID looked up by
#    command line + start time), retried up to 3 times;
#  - after the batch, `tasklist` is checked; any LTspice.exe still running whose command line
#    is one of this run's netlists is killed and recorded in leftover.log.
#
#  - LTspice gets the ABSOLUTE Windows path of the netlist, so runs executed in parallel
#    (all named chunk_000.cir) are distinguishable by command line.
#
# Phase 5 copy of phase4/src/p4_run.sh (unchanged logic).
# usage: phase5/src/p5_run.sh <run_dir> [parallel_jobs (<=4)] [timeout_seconds]
set -uo pipefail
RUN_DIR="$(realpath "$1")"
JOBS="${2:-4}"
TMO="${3:-600}"
LTSPICE_EXE="/mnt/c/Users/sugiu/AppData/Local/Programs/ADI/LTspice/LTspice.exe"
PWSH="/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
TASKKILL="/mnt/c/Windows/System32/taskkill.exe"
TASKLIST="/mnt/c/Windows/System32/tasklist.exe"
TIMING="${RUN_DIR}/timing.csv"
[ "$JOBS" -le 4 ] || JOBS=4

echo "chunk,start_epoch,seconds,exit_code" > "$TIMING"
rm -f "$RUN_DIR/ABORT" "$RUN_DIR/leftover.log"

find_pids() {  # $1 = cir Windows path (unique per run), $2 = start epoch (0 = any)
  "$PWSH" -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"name='LTspice.exe'\" |
    Where-Object { \$_.CommandLine -like '*-b $1*' -and
      \$_.CreationDate -ge [DateTimeOffset]::FromUnixTimeSeconds([int64]$2 - 5).LocalDateTime } |
    ForEach-Object { \$_.ProcessId }" 2>/dev/null | tr -d '\r'
}
kill_tree() {  # $1 = cir Windows path, $2 = start epoch; retries survive interop hiccups
  local pids k try
  for try in 1 2 3; do
    pids=$(find_pids "$1" "$2")
    [ -z "$pids" ] && { echo "${k:-none}"; return; }
    for k in $pids; do "$TASKKILL" /PID "$k" /F /T > /dev/null 2>&1; done
    sleep 1
  done
  echo "STILL RUNNING: $(find_pids "$1" "$2")"
}
run_one() {
  local cir="$1" t0 t1 rc
  t0=$(date +%s.%N)
  if [ "${ABORT_ON_TIMEOUT:-0}" = 1 ] && [ -f "$RUN_DIR/ABORT" ]; then
    echo "$(basename "$cir" .cir),${t0},0,125" >> "$TIMING"
    return
  fi
  local win
  win=$(wslpath -w "$cir")   # absolute path: the command line identifies the run uniquely
  (cd "$(dirname "$cir")" && timeout "$TMO" "$LTSPICE_EXE" -b "$win")
  rc=$?
  if [ "$rc" = 124 ]; then
    echo "timeout: $(basename "$cir") -> taskkill /F /T: $(kill_tree "$win" "${t0%.*}")"
    [ "${ABORT_ON_TIMEOUT:-0}" = 1 ] && touch "$RUN_DIR/ABORT"
  fi
  t1=$(date +%s.%N)
  echo "$(basename "$cir" .cir),${t0},$(echo "$t1 - $t0" | bc),${rc}" >> "$TIMING"
}
export -f run_one kill_tree find_pids
export LTSPICE_EXE TIMING TMO PWSH TASKKILL RUN_DIR

T0=$(date +%s)
ls "$RUN_DIR"/*.cir | xargs -P "$JOBS" -I{} bash -c 'run_one "$@"' _ {}
T1=$(date +%s)
echo "total_wall_seconds,$((T1 - T0))" > "${RUN_DIR}/wall.txt"
cat "${RUN_DIR}/wall.txt"
# leftover check: any LTspice.exe still running for one of this run's netlists
sleep 1
if "$TASKLIST" /FO CSV /NH 2>/dev/null | tr -d '\r' | grep -q '"LTspice.exe"'; then
  for cir in "$RUN_DIR"/*.cir; do
    b=$(wslpath -w "$cir")
    p=$(find_pids "$b" "$T0")
    if [ -n "$p" ]; then
      echo "$(date +%T) leftover $(basename "$cir") PID $p -> $(kill_tree "$b" "$T0")" | tee -a "$RUN_DIR/leftover.log"
    fi
  done
fi
for log in "$RUN_DIR"/*.log; do
  [ "$(basename "$log")" = leftover.log ] && continue
  if ! tr -d '\r' < "$log" | grep -q "Total elapsed time" \
     || tr -d '\r' < "$log" | grep -q -i -E "fatal|singular|error|source stepping failed|timestep too small"; then
    echo "PROBLEM: $log"
  fi
done
