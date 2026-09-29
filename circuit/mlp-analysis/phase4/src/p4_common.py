"""Phase 4 shared helpers: paths and the common 100-pattern set (read from Phase 3 outputs)."""

import json
import sys
from pathlib import Path

P4 = Path(__file__).resolve().parents[1]             # circuit/mlp-analysis/phase4
PROJECT = P4.parent                                   # circuit/mlp-analysis
sys.path.insert(0, str(PROJECT / "phase3" / "src"))   # p3_common (x10 + opening), Phase 1/2 modules
import p3_common as pc  # noqa: E402

OUT = PROJECT / "results" / "phase4"
P3OUT = PROJECT / "results" / "phase3"
RUNS4 = PROJECT / "work" / "p4_runs"
RUNS3 = PROJECT / "work" / "p3_runs"
CORE_MANIFEST = P3OUT / "netlists" / "NJU7032sub_X3_vosp" / "manifest.json"


def core_patterns():
    """(pattern_ids in Phase 3 order, {id: 'top'|'rand'}) of the Phase 3 common 100 patterns."""
    m = json.loads(CORE_MANIFEST.read_text())
    ids = [c["pattern_ids"][0] for c in m["chunks"]]
    groups = {int(k): v for k, v in m["groups"].items()}
    assert len(ids) == 100 and m["subset"] == [50, 50, 0] and set(ids) == set(groups)
    return ids, groups
