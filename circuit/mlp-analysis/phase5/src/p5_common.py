"""Phase 5 shared helpers: paths, supply, common 100 patterns (reuses Phase 3/4 helpers)."""

import json
import sys
from pathlib import Path

P5 = Path(__file__).resolve().parents[1]              # circuit/mlp-analysis/phase5
PROJECT = P5.parent
sys.path.insert(0, str(PROJECT / "phase4" / "src"))    # p4_common -> p3_common -> Phase 1/2 modules
import p4_common as p4c  # noqa: E402
import p3_common as pc  # noqa: E402

OUT = PROJECT / "results" / "phase5"
RUNS5 = PROJECT / "work" / "p5_runs"
COND = "X2"
VPOS, VNEG, VCC = 5.0, -0.5, 3.3
UNSTABLE_MV = 10.0                                     # |d| < 10 mV -> "判定不安定"
OPAMPS = json.loads((P5 / "config" / "opamps_p5.json").read_text())["configs"]
core_patterns = p4c.core_patterns
