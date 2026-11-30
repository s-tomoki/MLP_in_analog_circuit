"""Phase 6 Step 1: per-pattern features and edge-case flags (Python ideal, X2, [-0.5, 5] V).

Input side    : ink (lit pixels of the 24 wired ones), count, labels (mixed?), split,
                minimum Hamming distance to a pattern of the other (majority) class, blank.
Boundary      : Python tie, |d| < 10 mV / 50 mV, ReLU edge (any |pre_raw| < 50 mV).
Stress (pred.): activation code (sign of h0,h1,o0,o1 pre), lower-saturated add-sums,
                add-sum VID projection beta*(V_sat_low - V_ideal) (phase4_vid beta table),
                output-layer maximum.
"""

import csv
import json

import numpy as np

import p6_common as p6  # noqa: I001  (sets sys.path)
import p5_common as p5
import p3_common as pc

KEYS = ("h0", "h1", "o0", "o1")
RAIL_M02 = 0.025   # MCP6002 output dropout (spec_table): V_sat_low = V- + rail


def load_beta():
    beta = {}
    with open(p5.PROJECT / "results" / "phase4_vid" / "beta_table.csv") as f:
        for row in csv.DictReader(f):
            if row["cond"] == p5.COND:
                beta[row["neuron"]] = float(row["beta"])
    return beta


def main():
    p6.OUT.mkdir(parents=True, exist_ok=True)
    P = np.load(pc.P1 / "patterns.npz")
    pats = P["patterns"].astype(np.int64)
    cnt, lab, spl = P["counts"], P["label_counts"], P["split_counts"]
    ref = np.load(p5.OUT / "python_ref_X2_vm0p5.npz")
    c4 = np.load(pc.P1 / "case_results.npz")
    ids_core, groups = p5.core_patterns()
    n = len(pats)

    ink = pats.sum(1)
    mixed = (lab[:, 0] > 0) & (lab[:, 1] > 0)
    maj = np.where(lab[:, 1] > lab[:, 0], 1, 0)
    # Hamming distance matrix (4153 x 4153) and nearest pattern of the other majority class
    H = pats @ (1 - pats).T + (1 - pats) @ pats.T
    other = maj[None, :] != maj[:, None]
    Hm = np.where(other, H, 99)
    ham_other = Hm.min(1)
    nearest_other = Hm.argmin(1)

    d = ref["margin"]
    pred = ref["pred"]
    pre = {k: ref[f"{k}_pre_raw"] for k in KEYS}
    relu_edge = np.any([np.abs(pre[k]) < p6.RELU_EDGE_V for k in KEYS], axis=0)
    act_code = sum((pre[k] > 0).astype(int) << i for i, k in enumerate(KEYS))
    sat = {k: pre[k] < p5.VNEG for k in KEYS}
    sat_code = sum(sat[k].astype(int) << i for i, k in enumerate(KEYS))
    beta = load_beta()
    vsat = p5.VNEG + RAIL_M02
    vid = {k: np.where(pre[k] < vsat, beta[k] * (vsat - pre[k]), 0.0) for k in KEYS}
    l1max = np.maximum(ref["o0_post"], ref["o1_post"])

    rows = []
    for p in range(n):
        rows.append({
            "pattern_id": p, "count": int(cnt[p]), "n_label0": int(lab[p, 0]),
            "n_label1": int(lab[p, 1]), "n_train": int(spl[p, 0]), "n_test": int(spl[p, 1]),
            "majority_label": int(maj[p]), "mixed_label": int(mixed[p]),
            "ink": int(ink[p]), "blank": int(ink[p] == 0),
            "hamming_to_other_class": int(ham_other[p]),
            "nearest_other_pattern": int(nearest_other[p]),
            "core100_group": groups.get(p, ""),
            "pred_case4": int(c4["4__pred"][p]), "pred_py_X2": int(pred[p]),
            "d_py_V": float(d[p]), "tie_py": int(pred[p] == -1),
            "d_lt_10mV": int(abs(d[p]) < 0.010), "d_lt_50mV": int(abs(d[p]) < p6.D_NEAR_V),
            "relu_edge_50mV": int(relu_edge[p]), "act_code": int(act_code[p]),
            "sat_code": int(sat_code[p]), "l1max_py_V": float(l1max[p]),
            **{f"pre_{k}_V": float(pre[k][p]) for k in KEYS},
            **{f"vid_proj_{k}_V": float(vid[k][p]) for k in KEYS},
        })
    with open(p6.OUT / "edge_cases.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    w = cnt.astype(float)

    def share(mask):
        return {"patterns": int(mask.sum()), "samples": int(w[mask].sum()),
                "sample_pct": float(100 * w[mask].sum() / w.sum())}

    rep = {
        "n_patterns": n, "n_samples": int(w.sum()),
        "blank": share(ink == 0), "mixed_label": share(mixed),
        "singleton": share(cnt == 1),
        "ink_hist_samples": {int(i): int(w[ink == i].sum()) for i in np.unique(ink)},
        "hamming_other_hist_patterns": {int(h): int((ham_other == h).sum())
                                        for h in np.unique(ham_other)},
        "tie_py": share(pred == -1), "d_lt_10mV": share(np.abs(d) < 0.010),
        "d_lt_50mV": share(np.abs(d) < p6.D_NEAR_V), "relu_edge_50mV": share(relu_edge),
        "act_code_samples": {int(c): int(w[act_code == c].sum()) for c in np.unique(act_code)},
        "sat_code_samples": {int(c): int(w[sat_code == c].sum()) for c in np.unique(sat_code)},
        "vid_proj_max_V": {k: float(vid[k].max()) for k in KEYS},
        "l1max_py_V": float(l1max.max()),
    }
    (p6.OUT / "step1_features.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
