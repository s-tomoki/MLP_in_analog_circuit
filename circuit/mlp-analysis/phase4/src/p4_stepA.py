"""Phase 4 Step A: netlist diff checks + V1 (noD1) vs Python ideal on the common 100 patterns."""

import json
import re
import sys

import numpy as np

import p4_common as p4c  # noqa: I001  (sets sys.path)
import p2_load
import p3_common as pc

TOL_POST = 5e-3
VCC = 3.3
VNEG = -1.0
NEAR_RAIL = 20e-3


def element_lines(path):
    """Circuit element lines (no comments, no pixel-table sources, no reference subckt, no .step)."""
    out, in_ref = [], False
    for ln in path.read_text().splitlines():
        s = ln.strip()
        if s.startswith(".subckt ideal_diode_"):
            in_ref = True
            continue
        if in_ref:
            in_ref = not s.startswith(".ends")
            continue
        if (not s or s.startswith("*") or s.startswith("+") or s.startswith("V_IN_")
                or s.startswith(".step") or s.startswith(".param idx")):
            continue
        out.append(s)
    return out


def diff_checks():
    rep = {}
    for cond in pc.CONDS:
        p3 = element_lines(p4c.RUNS3 / f"V1_{cond}_vos0" / "chunk_000.cir")
        full = element_lines(p4c.RUNS4 / f"V1_{cond}_vos0_full" / "chunk_000.cir")
        nod1 = element_lines(p4c.RUNS4 / f"V1_{cond}_vos0_noD1" / "chunk_000.cir")
        same_as_p3 = sorted(p3) == sorted(full)
        removed = sorted(set(full) - set(nod1))
        added = sorted(set(nod1) - set(full))
        ok = (same_as_p3 and not added and len(removed) == 4
              and all(re.match(r"^D1_X(13|14|19|21) 0 X\1_N001 1N4007$", ln) for ln in removed))
        rep[cond] = {"full_equals_phase3": same_as_p3, "removed_by_noD1": removed,
                     "added_by_noD1": added, "ok": ok}
        if not ok:
            print(json.dumps(rep, indent=1))
            sys.exit(f"{cond}: netlist diff check failed")
    return rep


def main():
    rep = {"diff": diff_checks(), "v1": {}}
    ids, groups = p4c.core_patterns()
    ids = np.array(ids)
    pats = np.load(pc.P1 / "patterns.npz")
    w = pats["counts"]
    py = np.load(pc.OUT / "python_ideal.npz")
    p2_load.RUNS = p4c.RUNS4
    for cond in pc.CONDS:
        run = f"V1_{cond}_vos0_noD1"
        data, st, oa, info, man = p2_load.load_run(run, len(w))
        assert not np.isnan(data["v(class)"][ids]).any()
        r = {"neurons": {}}
        worst = 0.0
        zero = []   # post voltage where Python pre < 0 (ReLU "0")
        sat, d2v, d2i = [], [], []
        for key, s in st.items():
            post = p2_load.v(data, s["follower_out"])[ids]
            dout = p2_load.v(data, s["follower_inp"])[ids]  # ideal-diode OUT = follower input
            dop = p2_load.v(data, s["diode_opout"])[ids]
            e = post - py[f"{cond}__{key}_post"][ids]
            worst = max(worst, float(np.abs(e).max()))
            neg = py[f"{cond}__{key}_pre"][ids] < 0
            i_d2 = data[f"i(d2_{s['diode'].lower()})"][ids]
            r["neurons"][key] = {
                "post_max_abs_mV": float(np.abs(e).max() * 1e3),
                "relu0_post_max_mV": float(post[neg].max() * 1e3) if neg.any() else None,
                "relu0_diode_out_max_mV": float(dout[neg].max() * 1e3) if neg.any() else None,
                "negative_input_patterns": int(neg.sum()),
                "opamp_out_when_negative_V": [float(dop[neg].min()), float(dop[neg].max())]
                if neg.any() else None,
                "d2_reverse_V_max": float((dout - dop)[neg].max()) if neg.any() else None,
                "d2_reverse_current_nA_max": float(np.abs(i_d2[neg]).max() * 1e9)
                if neg.any() else None,
            }
            if neg.any():
                zero.append(float(post[neg].max()))
                sat.append(int(np.sum(dop[neg] <= VNEG + NEAR_RAIL)))
        vclass = data["v(class)"][ids]
        pred = (vclass > VCC / 2).astype(int)
        ppy = py[f"{cond}__pred"][ids]
        tie = ppy == -1
        r["mismatch_excl_ties"] = int(np.sum((pred != ppy) & ~tie))
        r["python_ties"] = int(tie.sum())
        r["class_at_ties_V"] = sorted({round(float(x), 3) for x in vclass[tie]})
        r["post_worst_mV"] = worst * 1e3
        r["relu0_worst_mV"] = max(zero) * 1e3 if zero else None
        r["saturated_diode_opamp_samples(pattern-neuron)"] = int(sum(sat))
        r["i_vminus_max_mA"] = float(data["i(v-)"][ids].max() * 1e3)
        r["pass"] = bool(worst <= TOL_POST and r["mismatch_excl_ties"] == 0)
        r["wall"] = (p4c.RUNS4 / run / "wall.txt").read_text().strip()
        rep["v1"][cond] = r
    p4c.OUT.mkdir(parents=True, exist_ok=True)
    (p4c.OUT / "stepA_report.json").write_text(json.dumps(rep, indent=1))
    for cond, r in rep["v1"].items():
        print(cond, "pass" if r["pass"] else "FAIL", f"post_worst={r['post_worst_mV']:.3f} mV",
              f"relu0_worst={r['relu0_worst_mV']:.4f} mV", f"mismatch={r['mismatch_excl_ties']}",
              f"ties={r['python_ties']} CLASS@ties={r['class_at_ties_V']}",
              f"I(V-)max={r['i_vminus_max_mA']:.2f} mA", r["wall"])
        for k, n in r["neurons"].items():
            print("   ", k, {kk: (round(v, 4) if isinstance(v, float) else v)
                            for kk, v in n.items()})
    print("diff:", {c: d["ok"] for c, d in rep["diff"].items()})


if __name__ == "__main__":
    main()
