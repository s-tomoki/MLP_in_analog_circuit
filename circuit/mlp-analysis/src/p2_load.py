"""Collect the stepped .op results of a Phase 2 run into arrays indexed by pattern_id."""

import json
import re

import numpy as np

import p2_raw
import paths

RUNS = paths.PROJECT_ROOT / "work" / "p2_runs"
KEYS = ("h0", "h1", "o0", "o1")


def opamp_nodes(cir_text):
    """XOA_<inst> inp inn vp vn out -> {inst: {...}}"""
    out = {}
    for m in re.finditer(r"^XOA_(\S+) (\S+) (\S+) (\S+) (\S+) (\S+) opamp$", cir_text, re.M):
        inst, inp, inn, vp, vn, o = m.groups()
        out[inst] = {"inp": inp, "inn": inn, "vp": vp, "vn": vn, "out": o}
    return out


def stages(run_dir):
    """Neuron key -> instance names and nets (from circuit_info.json and the netlist)."""
    info = json.loads((run_dir / "circuit_info.json").read_text())
    cir = next(run_dir.glob("chunk_*.cir")).read_text()
    oa = opamp_nodes(cir)
    st = {}
    neurons = sorted(info["neurons"], key=lambda n: (n["layer"], n["name"]))
    for key, nr in zip(KEYS, neurons):
        st[key] = {"name": nr["name"], "addsum": nr["addsum"], "diode": nr["diode"],
                   "follower": nr["follower"],
                   "addsum_out": oa[nr["addsum"]]["out"], "addsum_inp": oa[nr["addsum"]]["inp"],
                   "diode_opout": oa[nr["diode"]]["out"], "diode_inp": oa[nr["diode"]]["inp"],
                   "follower_out": oa[nr["follower"]]["out"],
                   "follower_inp": oa[nr["follower"]]["inp"]}
    return st, oa, info


def chunk_ok(run_dir, name):
    log = run_dir / f"{name}.log"
    return log.exists() and "Total elapsed time" in log.read_text(errors="ignore")


def load_run(run, n_patterns, allow_missing=False):
    """Return dict name -> array[n_patterns] (NaN where not simulated) and stage info.

    allow_missing: skip chunks that did not finish (timeout / no convergence).
    """
    run_dir = RUNS / run
    man = json.loads((run_dir / "manifest.json").read_text())
    data = {}
    for ch in man["chunks"]:
        if allow_missing and not chunk_ok(run_dir, ch["name"]):
            continue
        d = p2_raw.read_raw(run_dir / f"{ch['name']}.raw")
        pid = np.array(ch["pattern_ids"])
        npts = len(next(iter(d.values())))  # single-pattern chunks have no idx variable
        if npts != len(pid):
            raise RuntimeError(f"{run}/{ch['name']}: {npts} points, {len(pid)} patterns")
        for k, v in d.items():
            key = k.lower()
            if key == "idx":
                continue
            if key not in data:
                data[key] = np.full(n_patterns, np.nan)
            data[key][pid] = v
    st, oa, info = stages(run_dir)
    return data, st, oa, info, man


def v(data, net):
    return data[f"v({net.lower()})"]


def ix(data, inst, pin):
    """Current INTO the wrapper pin (LTspice sign). Output current delivered = -ix(...,'out')."""
    return data[f"ix(xoa_{inst.lower()}:{pin})"]
