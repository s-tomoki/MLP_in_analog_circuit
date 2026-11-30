"""Phase 3 shared helpers: paths, x10 scaling and opening (removal) of high-value resistor paths.

Phase 1/2 modules are imported unchanged from circuit/mlp-analysis/src.
"""

import copy
import json
import sys
from pathlib import Path

P3 = Path(__file__).resolve().parents[1]           # circuit/mlp-analysis/phase3
PROJECT = P3.parent                                 # circuit/mlp-analysis
sys.path.insert(0, str(PROJECT / "src"))

OUT = PROJECT / "results" / "phase3"
P1 = PROJECT / "results" / "phase1"
P2 = PROJECT / "results" / "phase2"
CFG = json.loads((P3 / "config" / "cases_p3.json").read_text())
SCALE = CFG["scale"]
CONDS = list(CFG["conditions"])


def load_rnd_net():
    return json.loads((P1 / "netlist_rnd.json").read_text())


def open_paths(net, threshold, scale=SCALE):
    """Remove every connection (resistor path) with a single part >= threshold after scaling.

    A series path (two parts) is removed as a whole if either part qualifies.
    GND / VCC resistors and Rf must never qualify (asserted).
    Returns (new_net, list of opened path names like 'R107+R132').
    """
    net = copy.deepcopy(net)
    opened = []
    if threshold is None:
        return net, opened
    for nr in net["neurons"]:
        assert nr["rf"] * scale < threshold, f"Rf of {nr['name']} would be opened"
        for side in ("neg", "pos"):
            keep = []
            for c in nr[side]:
                if any(v * scale >= threshold for v in c["part_values"]):
                    assert c["net"] not in ("0", "VCC"), f"{nr['name']}: {c['net']} would be opened"
                    opened.append("+".join(c["refs"]))
                else:
                    keep.append(c)
            nr[side] = keep
    return net, opened


def condition_net(cond):
    """(net, opened) for condition X*, with the opened list checked against the spec table."""
    c = CFG["conditions"][cond]
    net, opened = open_paths(load_rnd_net(), c["open_threshold"])
    if sorted(opened) != sorted(c["expected_open"]):
        raise SystemExit(f"{cond}: opened {sorted(opened)} != expected {sorted(c['expected_open'])}")
    return net, opened
