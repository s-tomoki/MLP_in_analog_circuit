"""Step 3: verify the V1 (near-ideal) LTspice run against Python case 4."""

import json

import numpy as np

import p2_load
import paths

P1 = paths.PROJECT_ROOT / "results" / "phase1"
P2 = paths.PROJECT_ROOT / "results" / "phase2"
TOL_POST = 5e-3
VCC = 3.3
VNEG = -1.0
NEAR_RAIL = 20e-3


def main(run="V1_vos0"):
    p = np.load(P1 / "patterns.npz")
    c4 = np.load(P1 / "case_results.npz")
    w = p["counts"].astype(float)
    n = len(w)
    data, st, oa, info, man = p2_load.load_run(run, n)
    assert not np.isnan(data["v(class)"]).any(), "missing patterns"

    rep = {"run": run, "n_patterns": n, "n_samples": int(w.sum()), "neurons": {}}
    worst = 0.0
    for key, s in st.items():
        post = p2_load.v(data, s["follower_out"])
        pre = p2_load.v(data, s["addsum_out"])
        e_post = post - c4[f"4__{key}_post"]
        e_pre = pre - c4[f"4__{key}_pre"]
        # level2 output stops ~13 mV above V- (-1 V) with rail=0: exclude samples within 20 mV
        not_sat = c4[f"4__{key}_pre"] > VNEG + NEAR_RAIL
        rep["neurons"][key] = {
            "name": s["name"],
            "post_max_abs_mV": float(np.abs(e_post).max() * 1e3),
            "post_mean_mV": float(np.average(e_post, weights=w) * 1e3),
            "pre_max_abs_mV(excl. within 20 mV of V-)": float(np.abs(e_pre[not_sat]).max() * 1e3),
            "diode_opout_minus_post_V(max, active)": float(
                np.max((p2_load.v(data, s["diode_opout"]) - post)[post > 1e-3])),
        }
        worst = max(worst, np.abs(e_post).max())

    vclass = data["v(class)"]
    pred = (vclass > VCC / 2).astype(int)
    p4 = c4["4__pred"]
    tie4 = p4 == -1
    mism = pred != p4
    rep["class"] = {
        "mismatch_patterns_excl_ties": int(np.sum(mism & ~tie4)),
        "mismatch_samples_excl_ties": int(np.sum(w * (mism & ~tie4))),
        "case4_tie_patterns": int(tie4.sum()),
        "case4_tie_samples": int(w[tie4].sum()),
        "class_at_ties_V": [float(x) for x in vclass[tie4]],
        "vclass_min_high": float(vclass[pred == 1].min()),
        "vclass_max_low": float(vclass[pred == 0].max()),
    }
    m_lt = data[f"v({st['o1']['follower_out'].lower()})"] - data[
        f"v({st['o0']['follower_out'].lower()})"]
    rep["margin_max_abs_diff_mV"] = float(np.abs(m_lt - c4["4__margin"]).max() * 1e3)
    rep["post_worst_mV"] = float(worst * 1e3)
    rep["pass"] = bool(worst <= TOL_POST and rep["class"]["mismatch_patterns_excl_ties"] == 0)
    P2.mkdir(parents=True, exist_ok=True)
    (P2 / "step3_v1_verify.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
