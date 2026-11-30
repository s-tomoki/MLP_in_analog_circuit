#!/usr/bin/env bash
# Copy the schematic + hierarchical blocks into work/ltspice and export a netlist with
# `LTspice.exe -netlist`. The original files under OneDrive are never touched.
set -euo pipefail
cd "$(dirname "$0")/.."

CFG=config/paths.json
get() { python3 -c "import json;print(json.load(open('$CFG'))['$1'])"; }
ASC_DIR=$(get asc_dir)
SYM_DIR=$(get sym_dir)
ASC_MAIN=$(get asc_main)
LTSPICE=$(get ltspice_exe)
WORK=work/ltspice

mkdir -p "$WORK/XOR"
cp "$ASC_DIR/$ASC_MAIN" "$WORK/"
cp "$SYM_DIR"/{add-sum,ideal-diode,voltage-follower}.{asc,asy} "$WORK/XOR/"

WIN_ASC=$(wslpath -w "$(realpath "$WORK/$ASC_MAIN")")
"$LTSPICE" -netlist "$WIN_ASC"
ls -l "$WORK"/*.net
