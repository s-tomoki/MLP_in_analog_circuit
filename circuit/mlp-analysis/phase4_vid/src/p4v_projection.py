"""Phase 4-VID projection (no new circuit evaluation): VID from Phase 3 python_ideal V_ideal in closed form.

V_ideal does not depend on V- or on the lower saturation level (the next layer sees max(V_out, 0)),
and no V_ideal reaches V+ - 0.25 V, so Phase 3's pre_raw (V- = -1 V) is valid for every condition here.
  add-sum : VID = beta (V_ideal - max(V_ideal, sat_low))
  diode   : VID = min(max(V_ideal, sat_low), 0)
  comp    : VID = margin (reference)
"""

import csv
import json

import numpy as np

import p4v_common as vc  # noqa: I001
from p4v_common import pc

KEYS = ("h0", "h1", "o0", "o1")
ADDSUM = {"h0": "X17", "h1": "X18", "o0": "X23", "o1": "X24"}
DIODE = {"h0": "X13", "h1": "X14", "o0": "X19", "o1": "X21"}
VF = 0.6


def load(cond):
    with open(vc.P3OUT / f"python_ideal_{cond}.csv") as f:
        rows = list(csv.DictReader(f))
    d = {"pid": np.array([int(r["pattern_id"]) for r in rows]),
         "w": np.array([int(r["count"]) for r in rows]),
         "margin": np.array([float(r["margin_V"]) for r in rows])}
    for k in KEYS:
        d[k] = np.array([float(r[f"{k}_pre_raw"]) for r in rows])
    return d


def stats(vid, d):
    a = np.abs(vid)
    i = int(np.argmax(a))
    s = {"max_abs": float(a[i]), "vid_at_max": float(vid[i]), "pid": int(d["pid"][i]),
         "count_at_max": int(d["w"][i])}
    for t in vc.THRESHOLDS:
        m = a > t + 1e-12
        s[f"n_gt{t}"] = int(d["w"][m].sum())
        s[f"p_gt{t}"] = int(m.sum())
    return s


def main():
    beta = {(r["cond"], r["neuron"]): r for r in csv.DictReader(open(vc.OUT / "beta_table.csv"))}
    rows, extra = [], {}
    pats = np.load(vc.P1 / "patterns.npz")["patterns"]
    for cond in pc.CONDS:
        d = load(cond)
        assert int(d["w"].sum()) == 14780 and len(d["w"]) == 4153
        vmax = max(d[k].max() for k in KEYS)
        extra[cond] = {"max_v_ideal": float(vmax)}
        for vn_name, vneg in vc.VNEGS.items():
            for sat in vc.SATS:
                lo, hi = vc.sat_limits(vneg, sat)
                assert vmax < hi
                for k in KEYS:
                    b = beta[(cond, k)]
                    bt = float(b["beta"])
                    vout = np.maximum(d[k], lo)
                    vid_a = bt * (d[k] - vout)
                    vid_d = np.minimum(vout, 0.0)
                    rsum = float(b["Rth_P_ohm"]) + float(b["Rth_N_ohm"])
                    for amp, vid, ref in (("addsum", vid_a, ADDSUM[k]), ("diode", vid_d, DIODE[k])):
                        s = stats(vid, d)
                        a = np.abs(vid)
                        r_in = rsum if amp == "addsum" else vc.R1_LOAD
                        i_in = np.where(a > VF, (a - VF) / r_in, 0.0)
                        row = {"cond": cond, "vneg": vn_name, "sat": sat, "neuron": k, "amp": amp,
                               "ref": ref, "beta": bt if amp == "addsum" else 1.0,
                               "sat_low": lo, "n_sat_low": int(d["w"][d[k] < lo].sum()),
                               "p_sat_low": int((d[k] < lo).sum()), **s,
                               "margin_to_1V": vc.VID_ABSMAX - s["max_abs"],
                               "pass": s["max_abs"] < vc.VID_ABSMAX,
                               "iin_max_uA": float(i_in.max() * 1e6),
                               "iin_p": int((i_in > 0).sum()), "iin_n": int(d["w"][i_in > 0].sum()),
                               "v_ideal_min": float(d[k].min()),
                               # V_ideal below which |VID| >= 1 V (add-sum only)
                               "v_ideal_limit": lo - vc.VID_ABSMAX / bt if amp == "addsum" else ""}
                        rows.append(row)
        extra[cond]["comp_max_abs"] = float(np.abs(d["margin"]).max())
        for k in KEYS:
            order = np.argsort(d[k])[:5]
            extra[cond][f"{k}_worst"] = [{"pid": int(d["pid"][i]), "count": int(d["w"][i]),
                                         "v_ideal": float(d[k][i]),
                                         "n_on": int(pats[d["pid"][i]].sum())} for i in order]
            extra[cond][f"{k}_pct"] = {q: float(np.percentile(np.repeat(d[k], d["w"]), q))
                                       for q in (1, 5, 50)}
    with open(vc.OUT / "vid_projection.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (vc.OUT / "vid_projection_extra.json").write_text(json.dumps(extra, indent=1))


if __name__ == "__main__":
    main()
