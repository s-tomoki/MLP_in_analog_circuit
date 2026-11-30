"""Phase 4-VID shared helpers: paths, supply / saturation conditions (NJM2732), Phase 3 reuse."""

import sys
from pathlib import Path

P4V = Path(__file__).resolve().parents[1]            # circuit/mlp-analysis/phase4_vid
PROJECT = P4V.parent                                  # circuit/mlp-analysis
sys.path.insert(0, str(PROJECT / "phase3" / "src"))   # p3_common (x10 + opening), Phase 1/2 modules
import p3_common as pc  # noqa: E402

OUT = PROJECT / "results" / "phase4_vid"
P1 = pc.P1
P3OUT = pc.OUT

VPOS = 5.0
VNEGS = {"vm0p5": -0.5, "vm1p0": -1.0}                # main: -0.5 V, comparison: -1.0 V
VCC = 3.3
VOL_MAX = 0.25                                        # NJM2732 VOL2 max (V+=5 V, RL=2k)
VOH_DROP = 0.25                                       # V+ - VOH2 min (4.75 V)
VID_ABSMAX = 1.0                                      # NJM2732 differential input voltage, abs max
R1_LOAD = 10e3                                        # ideal-diode load (not scaled)
SATS = ("rail", "vol")
THRESHOLDS = (0.5, 0.7, 0.8, 1.0)


def sat_limits(vneg, sat):
    """(sat_low, sat_high) of an op-amp output for saturation condition 'rail' | 'vol'."""
    if sat == "rail":
        return vneg, VPOS
    return vneg + VOL_MAX, VPOS - VOH_DROP
