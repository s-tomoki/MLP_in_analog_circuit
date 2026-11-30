"""Phase 5 Step 2: V1 (near-ideal) vs Python reference (X2, [-0.5, 5] V), common 100 patterns.

Classification from d = V(L1_P1) - V(L1_P0): 1 if d > 0, 0 if d < 0, 'unstable' if |d| < 10 mV.
"""

import json

import numpy as np

import p5_common as p5  # noqa: I001  (sets sys.path)
import p2_load

TOL_POST = 5e-3
KEYS = ("h0", "h1", "o0", "o1")


def classify(d, thr=p5.UNSTABLE_MV * 1e-3):
    return np.where(np.abs(d) < thr, -2, np.where(d > 0, 1, 0))   # -2 = unstable


def main(run="V1_vos0"):
    ids, groups = p5.core_patterns()
    ids = np.array(ids)
    ref = np.load(p5.OUT / "python_ref_X2_vm0p5.npz")
    n = len(ref["pred"])
    p2_load.RUNS = p5.RUNS5
    data, st, oa, info, man = p2_load.load_run(run, n)
    V = lambda net: p2_load.v(data, net)[ids]  # noqa: E731
    rep = {"run": run, "neurons": {}}
    worst = 0.0
    for k, s in st.items():
        post = V(s["follower_out"])
        e = post - ref[f"{k}_post"][ids]
        neg = ref[f"{k}_pre"][ids] < 0
        dop = V(s["diode_opout"])
        rep["neurons"][k] = {
            "post_max_abs_mV": float(np.abs(e).max() * 1e3),
            "pre_max_abs_mV(excl. within 20 mV of V-)": float(np.abs(
                (V(s["addsum_out"]) - ref[f"{k}_pre"][ids])[ref[f"{k}_pre"][ids] > p5.VNEG + 0.02]
            ).max() * 1e3),
            "relu0_max_mV": float(post[neg].max() * 1e3) if neg.any() else None,
            "diode_opout_when_negative_V": [float(dop[neg].min()), float(dop[neg].max())]
            if neg.any() else None,
        }
        worst = max(worst, float(np.abs(e).max()))
    d = V(st["o1"]["follower_out"]) - V(st["o0"]["follower_out"])
    d_py = ref["margin"][ids]
    c_lt, c_py = classify(d), classify(d_py)
    stable = (c_lt != -2) & (c_py != -2)
    rep["unstable_patterns"] = {"ltspice": int((c_lt == -2).sum()), "python": int((c_py == -2).sum())}
    rep["mismatch_excl_unstable"] = int(np.sum((c_lt != c_py) & stable))
    rep["d_max_abs_diff_mV"] = float(np.abs(d - d_py).max() * 1e3)
    rep["post_worst_mV"] = worst * 1e3
    rep["i_vminus_max_mA"] = float(data["i(v-)"][ids].max() * 1e3)
    rep["pass"] = bool(worst <= TOL_POST and rep["mismatch_excl_unstable"] == 0)
    rep["wall"] = (p5.RUNS5 / run / "wall.txt").read_text().strip()
    (p5.OUT / "step2_v1_verify.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
