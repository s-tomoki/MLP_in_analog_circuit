"""Phase 4-VID Step 1: beta table per neuron / condition, and check against Phase 3 python_ideal."""

import csv
import json

import numpy as np

import p4v_common as vc  # noqa: I001  (sets sys.path)
import dataset
import p4v_model as vm
from p4v_common import pc

KEYS = ("h0", "h1", "o0", "o1")
TOL = 1e-3


def beta_rows():
    rows = []
    for cond in pc.CONDS:
        net, opened = pc.condition_net(cond)
        for key, name in zip(KEYS, vm.neuron_names(net)):
            nr = next(x for x in net["neurons"] if x["name"] == name)
            if any(c["net"] == "0" for c in nr["neg"]):
                raise SystemExit(f"{cond} {name}: GND resistor on NEG node -> STOP (spec §6)")
            k = vm.neuron_constants(nr, pc.SCALE)
            neg = ";".join(f"{'+'.join(c['refs'])}:{c['net']}:{c['ohm'] * pc.SCALE:.0f}" for c in nr["neg"])
            rows.append({"cond": cond, "neuron": key, "name": name, "addsum": nr["addsum"],
                         "n_neg": len(nr["neg"]), "n_pos": len(nr["pos"]),
                         "sum_Gn_S": k["sum_gn"], "Gf_S": k["gf"], "Rf_ohm": nr["rf"] * pc.SCALE,
                         "beta": k["beta"], "sum_Gp_S": k["sum_gp"], "Rth_P_ohm": k["rth_p"],
                         "Rth_N_ohm": k["rth_n"], "neg_resistors": neg})
    return rows


def check_vs_phase3(X, w):
    npz = np.load(vc.P3OUT / "python_ideal.npz")
    lo, hi = vc.sat_limits(-1.0, "rail")
    out = {}
    for cond in pc.CONDS:
        net, _ = pc.condition_net(cond)
        r = vm.evaluate(net, X, lo, hi, pc.SCALE, vcc=vc.VCC)
        with open(vc.P3OUT / f"python_ideal_{cond}.csv") as f:
            csvr = list(csv.DictReader(f))
        assert len(csvr) == len(w)
        d = {}
        for key, name in zip(KEYS, vm.neuron_names(net)):
            n = r[name]
            for mine, theirs in (("v_ideal", "pre_raw"), ("v_out", "pre"), ("post", "post"), ("vp", "vp")):
                ref_csv = np.array([float(x[f"{key}_{theirs}"]) for x in csvr])
                d[f"{key}_{mine}_vs_csv_V"] = float(np.abs(n[mine] - ref_csv).max())
                d[f"{key}_{mine}_vs_npz_V"] = float(np.abs(n[mine] - npz[f"{cond}__{key}_{theirs}"]).max())
            d[f"{key}_sat_eq_clip"] = bool(np.array_equal(n["sat"], npz[f"{cond}__{key}_clip"]))
            d[f"{key}_vid_two_paths_V"] = float(np.abs(n["vid_addsum"] - n["vid_addsum_direct"]).max())
            d[f"{key}_vid_unsat_max_V"] = float(np.abs(n["vid_addsum_direct"][n["sat"] == 0]).max())
        d["pred_equal"] = bool(np.array_equal(r["_class"], npz[f"{cond}__pred"]))
        d["margin_vs_npz_V"] = float(np.abs(r["_margin"] - npz[f"{cond}__margin"]).max())
        vals = [v for k, v in d.items() if k.endswith("_vs_csv_V") or k.endswith("_vs_npz_V")]
        d["PASS"] = (max(vals) <= TOL and d["pred_equal"]
                     and all(d[f"{k}_sat_eq_clip"] for k in KEYS)
                     and max(d[f"{k}_vid_two_paths_V"] for k in KEYS) < 1e-9
                     and max(d[f"{k}_vid_unsat_max_V"] for k in KEYS) < 1e-9)
        out[cond] = d
    return out


def main():
    vc.OUT.mkdir(parents=True, exist_ok=True)
    pats = np.load(vc.P1 / "patterns.npz")
    X = dataset.expand_active(pats["patterns"])
    w = pats["counts"]
    assert len(w) == 4153 and int(w.sum()) == 14780

    rows = beta_rows()
    with open(vc.OUT / "beta_table.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    chk = check_vs_phase3(X, w)
    (vc.OUT / "step1_report.json").write_text(json.dumps({"beta_table": rows, "check_vs_phase3": chk},
                                                         indent=1))

    for r in rows:
        print(f"{r['cond']} {r['neuron']} {r['addsum']}  nNEG={r['n_neg']:2d}  sumGn={r['sum_Gn_S'] * 1e6:8.3f} uS"
              f"  Gf={r['Gf_S'] * 1e6:6.1f} uS  beta={r['beta']:.4f}  RthP={r['Rth_P_ohm'] / 1e3:6.3f}k"
              f"  RthN={r['Rth_N_ohm'] / 1e3:6.3f}k")
        print("     NEG:", r["neg_resistors"])
    for cond, d in chk.items():
        worst = max(v for k, v in d.items() if k.endswith("_vs_csv_V") or k.endswith("_vs_npz_V"))
        print(f"{cond}: PASS={d['PASS']} max|diff| vs Phase 3 = {worst:.3g} V, pred_equal={d['pred_equal']},"
              f" VID two-path max={max(d[f'{k}_vid_two_paths_V'] for k in KEYS):.2g} V,"
              f" unsat VID max={max(d[f'{k}_vid_unsat_max_V'] for k in KEYS):.2g} V")


if __name__ == "__main__":
    main()
