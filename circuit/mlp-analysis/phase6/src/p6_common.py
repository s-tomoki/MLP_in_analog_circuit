"""Phase 6 shared helpers: MCP6002 (M02u) full-pattern evaluation. Reuses Phase 5 helpers."""

import sys
from pathlib import Path

P6 = Path(__file__).resolve().parents[1]              # circuit/mlp-analysis/phase6
PROJECT = P6.parent
sys.path.insert(0, str(PROJECT / "phase5" / "src"))    # p5_common -> Phase 1-4 modules
import p5_common as p5  # noqa: E402

OUT = PROJECT / "results" / "phase6"
RUNS6 = PROJECT / "work" / "p6_runs"
CHUNKS = 24
RELU_EDGE_V = 0.050       # |pre| < 50 mV: Vos x gain can move the ReLU state
D_NEAR_V = 0.050          # |d| < 50 mV: near the decision boundary
