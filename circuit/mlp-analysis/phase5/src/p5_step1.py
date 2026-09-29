"""Phase 5 Step 1: Python ideal reference for X2 with rails [-0.5, 5] V."""

import csv
import json

import numpy as np

import p5_common as p5  # noqa: I001  (sets sys.path)
import circuit_model
import dataset
import p3_common as pc

KEYS = ("h0", "h1", "o0", "o1")


def evaluate(net, X, vneg):
    res = circuit_model.evaluate(net, X, {"vpos": p5.VPOS, "vneg": vneg}, impedance_scale=pc.SCALE)
    r = {}
    for key, name in zip(KEYS, circuit_model.neuron_names(net)):
        for fld in ("vp", "pre_raw", "pre", "post", "clip"):
            r[f"{key}_{fld}"] = res[name][fld]
    r["pred"], r["margin"] = res["_class"], res["_margin"]
    return r


def main():
    p5.OUT.mkdir(parents=True, exist_ok=True)
    pats = np.load(pc.P1 / "patterns.npz")
    X = dataset.expand_active(pats["patterns"])
    w = pats["counts"]
    net, opened = pc.condition_net(p5.COND)
    r05 = evaluate(net, X, p5.VNEG)
    r10 = evaluate(net, X, -1.0)
    py3 = np.load(pc.OUT / "python_ideal.npz")
    ids, groups = p5.core_patterns()
    ids = np.array(ids)
    rep = {"cond": p5.COND, "opened": opened, "rails": [p5.VNEG, p5.VPOS]}
    # ReLU outputs and classification must not depend on the lower rail (all V_ideal > V+ never)
    rep["post_equal_vs_-1V"] = {k: bool(np.array_equal(r05[f"{k}_post"], r10[f"{k}_post"]))
                                for k in KEYS}
    rep["pred_equal_vs_-1V"] = bool(np.array_equal(r05["pred"], r10["pred"]))
    rep["phase3_X2_matches_-1V"] = bool(np.allclose(r10["o1_post"], py3["X2__o1_post"])
                                        and np.array_equal(r10["pred"], py3["X2__pred"]))
    rep["upper_clip_any"] = bool(any((r05[f"{k}_clip"] == 1).any() for k in KEYS))
    sat = {}
    for k in KEYS:
        s05, s10 = r05[f"{k}_clip"] == -1, r10[f"{k}_clip"] == -1
        sat[k] = {"samples_-0.5V": int(w[s05].sum()), "samples_-1V": int(w[s10].sum()),
                  "core100_patterns_-0.5V": int(s05[ids].sum()),
                  "core100_patterns_-1V": int(s10[ids].sum())}
    rep["lower_saturation"] = sat
    ties = r05["pred"] == -1
    d = r05["margin"]
    rep["core100"] = {
        "ties_patterns": int(ties[ids].sum()),
        "unstable_|d|<10mV_patterns": int((np.abs(d[ids]) < p5.UNSTABLE_MV * 1e-3).sum()),
        "by_group_ties": {g: int(sum(ties[i] for i in ids if groups[int(i)] == g))
                          for g in ("top", "rand")},
    }
    np.savez(p5.OUT / "python_ref_X2_vm0p5.npz", **r05)
    with open(p5.OUT / "python_ref_X2_vm0p5_core100.csv", "w", newline="") as f:
        wr = csv.writer(f)
        cols = [k for k in r05 if k not in ("pred", "margin")]
        wr.writerow(["pattern_id", "group", "count", "pred", "d_V"] + cols)
        for i in ids:
            wr.writerow([i, groups[int(i)], w[i], r05["pred"][i], f"{d[i]:.6g}"]
                        + [f"{r05[c][i]:.6g}" for c in cols])
    (p5.OUT / "step1_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
