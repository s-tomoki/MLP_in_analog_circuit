"""Phase 3 Step B: verify the V1 (near-ideal) LTspice runs X0..X3 against the Python ideal model."""

import json

import numpy as np

import p3_common as pc  # noqa: I001  (sets sys.path for the Phase 1/2 modules)
import p2_load
import p2_raw

p2_load.RUNS = pc.PROJECT / "work" / "p3_runs"
TOL_POST = 5e-3
VCC = 3.3
VNEG = -1.0
NEAR_RAIL = 20e-3


def pixel_currents(data, run):
    """Per-pixel max |I| over all patterns and the all-High total (from allhigh.raw).

    I(V_IN_k) is the current into the source's + terminal; the source delivers -I.
    """
    names = sorted((k for k in data if k.startswith("i(v_in_")), key=lambda k: int(k[7:-1]))
    per = {k[2:-1].upper(): float(np.nanmax(np.abs(data[k]))) for k in names}
    ah = p2_raw.read_raw(p2_load.RUNS / run / "allhigh.raw")
    ah = {k.lower(): v[0] for k, v in ah.items()}
    delivered = {k[2:-1].upper(): float(-ah[k]) for k in ah if k.startswith("i(v_in_")}
    return per, delivered


def main():
    pats = np.load(pc.P1 / "patterns.npz")
    w = pats["counts"].astype(float)
    n = len(w)
    py = np.load(pc.OUT / "python_ideal.npz")
    rep = {}
    for cond in pc.CONDS:
        run = f"V1_{cond}_vos0"
        data, st, oa, info, man = p2_load.load_run(run, n)
        assert not np.isnan(data["v(class)"]).any(), f"{run}: missing patterns"
        r = {"neurons": {}}
        worst = 0.0
        for key, s in st.items():
            post = p2_load.v(data, s["follower_out"])
            pre = p2_load.v(data, s["addsum_out"])
            e_post = post - py[f"{cond}__{key}_post"]
            e_pre = pre - py[f"{cond}__{key}_pre"]
            ok_pre = py[f"{cond}__{key}_pre"] > VNEG + NEAR_RAIL
            r["neurons"][key] = {
                "post_max_abs_mV": float(np.abs(e_post).max() * 1e3),
                "pre_max_abs_mV(excl. within 20 mV of V-)": float(np.abs(e_pre[ok_pre]).max() * 1e3),
            }
            worst = max(worst, float(np.abs(e_post).max()))
        vclass = data["v(class)"]
        pred = (vclass > VCC / 2).astype(int)
        ppy = py[f"{cond}__pred"]
        tie = ppy == -1
        r["python_ties_patterns"] = int(tie.sum())
        r["python_ties_samples"] = int(w[tie].sum())
        r["mismatch_patterns_excl_ties"] = int(np.sum((pred != ppy) & ~tie))
        r["class_at_ties_V"] = sorted({round(float(x), 3) for x in vclass[tie]})
        m = (p2_load.v(data, st["o1"]["follower_out"]) - p2_load.v(data, st["o0"]["follower_out"]))
        r["margin_max_abs_diff_mV"] = float(np.abs(m - py[f"{cond}__margin"]).max() * 1e3)
        r["post_worst_mV"] = worst * 1e3
        per, ah = pixel_currents(data, run)
        r["pixel_current_max_uA"] = {k: round(v * 1e6, 2) for k, v in per.items()}
        r["pixel_current_max_uA_overall"] = round(max(per.values()) * 1e6, 2)
        r["allhigh_total_uA"] = round(sum(ah.values()) * 1e6, 2)
        r["allhigh_per_pixel_uA"] = {k: round(v * 1e6, 2) for k, v in ah.items()}
        r["opened"] = man.get("opened")
        r["pass"] = bool(worst <= TOL_POST and r["mismatch_patterns_excl_ties"] == 0)
        timing = (p2_load.RUNS / run / "wall.txt").read_text().strip()
        r["wall"] = timing
        rep[cond] = r
    (pc.OUT / "stepB_v1_verify.json").write_text(json.dumps(rep, indent=1))
    for cond, r in rep.items():
        print(cond, "pass" if r["pass"] else "FAIL", f"post_worst={r['post_worst_mV']:.3f} mV",
              f"mismatch={r['mismatch_patterns_excl_ties']}", f"ties={r['python_ties_patterns']}",
              f"CLASS@ties={r['class_at_ties_V']}",
              f"pixel_max={r['pixel_current_max_uA_overall']} uA",
              f"allhigh_total={r['allhigh_total_uA']} uA", r["wall"])
        print("   ", {k: round(v["pre_max_abs_mV(excl. within 20 mV of V-)"], 3)
                      for k, v in r["neurons"].items()})


if __name__ == "__main__":
    main()
