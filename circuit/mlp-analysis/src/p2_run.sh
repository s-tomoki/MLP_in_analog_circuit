#!/usr/bin/env bash
# Run every chunk_*.cir of a Phase 2 run directory with LTspice in batch mode (-b), in parallel.
# Each netlist carries `.options threads=1`; parallelism is controlled here with xargs -P
# (same approach as circuit/fan-in-analysis/run_fanin_batch.sh).
#
# `timeout` only kills the WSL-side interop wrapper, not LTspice.exe itself, so on timeout the
# Windows process started for that chunk (matched by command line and start time) is killed too.
#
# usage: src/p2_run.sh <run_dir> [parallel_jobs] [timeout_seconds]
set -uo pipefail
RUN_DIR="$(realpath "$1")"
JOBS="${2:-12}"
TMO="${3:-3600}"
LTSPICE_EXE="/mnt/c/Users/sugiu/AppData/Local/Programs/ADI/LTspice/LTspice.exe"
PWSH="/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
TIMING="${RUN_DIR}/timing.csv"

echo "chunk,start_epoch,seconds,exit_code" > "$TIMING"
kill_windows() {  # $1 = cir basename, $2 = start epoch
  "$PWSH" -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"name='LTspice.exe'\" |
    Where-Object { \$_.CommandLine -like '*-b $1' -and
      \$_.CreationDate -ge [DateTimeOffset]::FromUnixTimeSeconds([int64]$2 - 5).LocalDateTime } |
    ForEach-Object { Stop-Process -Id \$_.ProcessId -Force; \$_.ProcessId }" | tr -d '\r'
}
run_one() {
  local cir="$1" t0 t1 rc
  t0=$(date +%s.%N)
  (cd "$(dirname "$cir")" && timeout "$TMO" "$LTSPICE_EXE" -b "$(basename "$cir")")
  rc=$?
  if [ "$rc" = 124 ]; then
    echo "timeout: $(basename "$cir") -> killed PID $(kill_windows "$(basename "$cir")" "${t0%.*}")"
  fi
  t1=$(date +%s.%N)
  echo "$(basename "$cir" .cir),${t0},$(echo "$t1 - $t0" | bc),${rc}" >> "$TIMING"
}
export -f run_one kill_windows
export LTSPICE_EXE TIMING TMO PWSH

T0=$(date +%s.%N)
ls "$RUN_DIR"/chunk_*.cir | xargs -P "$JOBS" -I{} bash -c 'run_one "$@"' _ {}
T1=$(date +%s.%N)
echo "total_wall_seconds,$(echo "$T1 - $T0" | bc)" > "${RUN_DIR}/wall.txt"
cat "${RUN_DIR}/wall.txt"
# chunks that did not finish. A failed direct Newton / gmin stepping followed by a successful
# source stepping is a converged result and is not reported.
for log in "$RUN_DIR"/chunk_*.log; do
  if ! tr -d '\r' < "$log" | grep -q "Total elapsed time" \
     || tr -d '\r' < "$log" | grep -q -i -E "fatal|singular|error|source stepping failed|timestep too small"; then
    echo "PROBLEM: $log"
  fi
done
