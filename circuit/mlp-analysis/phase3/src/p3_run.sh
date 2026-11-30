#!/usr/bin/env bash
# Run every chunk_*.cir of a Phase 2 run directory with LTspice in batch mode (-b), in parallel.
# Each netlist carries `.options threads=1`; parallelism is controlled here with xargs -P
# (same approach as circuit/fan-in-analysis/run_fanin_batch.sh).
#
# `timeout` only kills the WSL-side interop wrapper, not LTspice.exe itself, so on timeout the
# Windows process started for that chunk (matched by command line and start time) is killed too.
#
# Phase 3 copy of src/p2_run.sh (default 4 parallel jobs; runs chunk_*.cir and allhigh.cir).
# usage: phase3/src/p3_run.sh <run_dir> [parallel_jobs] [timeout_seconds]
set -uo pipefail
RUN_DIR="$(realpath "$1")"
JOBS="${2:-4}"   # LTspice: at most 4 in parallel (memory)
TMO="${3:-3600}"
LTSPICE_EXE="/mnt/c/Users/sugiu/AppData/Local/Programs/ADI/LTspice/LTspice.exe"
PWSH="/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
TIMING="${RUN_DIR}/timing.csv"

echo "chunk,start_epoch,seconds,exit_code" > "$TIMING"
rm -f "$RUN_DIR/ABORT"
# ABORT_ON_TIMEOUT=1: after the first timeout, remaining chunks are skipped (exit_code 125)
kill_windows() {  # $1 = cir basename, $2 = start epoch
  "$PWSH" -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"name='LTspice.exe'\" |
    Where-Object { \$_.CommandLine -like '*-b $1' -and
      \$_.CreationDate -ge [DateTimeOffset]::FromUnixTimeSeconds([int64]$2 - 5).LocalDateTime } |
    ForEach-Object { Stop-Process -Id \$_.ProcessId -Force; \$_.ProcessId }" | tr -d '\r'
}
run_one() {
  local cir="$1" t0 t1 rc
  t0=$(date +%s.%N)
  if [ "${ABORT_ON_TIMEOUT:-0}" = 1 ] && [ -f "$RUN_DIR/ABORT" ]; then  # an earlier chunk timed out
    echo "$(basename "$cir" .cir),${t0},0,125" >> "$TIMING"
    return
  fi
  (cd "$(dirname "$cir")" && timeout "$TMO" "$LTSPICE_EXE" -b "$(basename "$cir")")
  rc=$?
  if [ "$rc" = 124 ]; then
    echo "timeout: $(basename "$cir") -> killed PID $(kill_windows "$(basename "$cir")" "${t0%.*}")"
    [ "${ABORT_ON_TIMEOUT:-0}" = 1 ] && touch "$RUN_DIR/ABORT"
  fi
  t1=$(date +%s.%N)
  echo "$(basename "$cir" .cir),${t0},$(echo "$t1 - $t0" | bc),${rc}" >> "$TIMING"
}
export -f run_one kill_windows
export LTSPICE_EXE TIMING TMO PWSH RUN_DIR

T0=$(date +%s.%N)
ls "$RUN_DIR"/*.cir | xargs -P "$JOBS" -I{} bash -c 'run_one "$@"' _ {}
T1=$(date +%s.%N)
echo "total_wall_seconds,$(echo "$T1 - $T0" | bc)" > "${RUN_DIR}/wall.txt"
cat "${RUN_DIR}/wall.txt"
# chunks that did not finish. A failed direct Newton / gmin stepping followed by a successful
# source stepping is a converged result and is not reported.
for log in "$RUN_DIR"/*.log; do
  if ! tr -d '\r' < "$log" | grep -q "Total elapsed time" \
     || tr -d '\r' < "$log" | grep -q -i -E "fatal|singular|error|source stepping failed|timestep too small"; then
    echo "PROBLEM: $log"
  fi
done
