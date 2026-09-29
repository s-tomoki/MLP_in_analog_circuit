"""Phase 3 Step A: ideal (Python) evaluation of X0..X3 (x10, opened paths, +5/-1 V)."""

import csv
import json

import numpy as np

import p3_common as pc  # noqa: I001  (sets sys.path for the Phase 1/2 modules)
import circuit_model
import dataset
import netlist_extract  # noqa: F401  (kept for parity with Phase 1 tooling)

KEYS = ("h0", "h1", "o0", "o1")
TIE = circuit_model.TIE
E24 = [1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
       3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1]


def evaluate(net, X):
    res = circuit_model.evaluate(net, X, pc.CFG["rails"], impedance_scale=pc.SCALE)
    r = {}
    for key, name in zip(KEYS, circuit_model.neuron_names(net)):
        for fld in ("vp", "pre_raw", "pre", "post", "clip"):
            r[f"{key}_{fld}"] = res[name][fld]
    r["pred"], r["margin"] = res["_class"], res["_margin"]
    return r


def wpct_samples(v, w, qs):
    """Percentiles over the expanded samples (numpy linear interpolation)."""
    return [float(x) for x in np.percentile(np.repeat(v, w), qs)]


def metrics(r, r4, w, labels_counts):
    p, p4 = r["pred"], r4["pred"]
    flip = (p != p4) & (p != TIE) & (p4 != TIE)
    new_tie = (p == TIE) & (p4 != TIE)
    un_tie = (p != TIE) & (p4 == TIE)
    correct = np.where(p == TIE, 0, labels_counts[np.arange(len(p)), np.clip(p, 0, 1)])
    am = np.abs(r["margin"])
    return {
        "changes": [int(np.sum(w * (p != p4))), int(np.sum(w * flip)), int(np.sum(w * new_tie)),
                    int(np.sum(w * un_tie))],
        "label_acc": float(correct.sum() / w.sum()),
        "ties": int(np.sum(w * (p == TIE))),
        "p1": wpct_samples(am, w, [1])[0], "p5": wpct_samples(am, w, [5])[0],
        "lt03": float(np.sum(w * (am < 0.3)) / w.sum()),
        "comp_max": float(max(r["o0_post"].max(), r["o1_post"].max())),
        "max_dmargin_mV": float(np.abs(r["margin"] - r4["margin"]).max() * 1e3),
    }


def check(m, e):
    """Compare with the spec table at its displayed precision."""
    bad = []
    if m["changes"] != e["changes"]:
        bad.append(f"changes {m['changes']} != {e['changes']}")
    if m["ties"] != e["ties"]:
        bad.append(f"ties {m['ties']} != {e['ties']}")
    for k, nd in (("label_acc", 4), ("lt03", 4), ("p1", 3), ("p5", 3), ("comp_max", 3)):
        if round(m[k], nd) != round(e[k], nd):
            bad.append(f"{k} {m[k]:.6f} != {e[k]}")
    if round(m["max_dmargin_mV"]) != e["max_dmargin_mV"]:
        bad.append(f"max_dmargin_mV {m['max_dmargin_mV']:.2f} != {e['max_dmargin_mV']}")
    return bad


def e_series(v):
    m = round(v / 10 ** np.floor(np.log10(v)), 3)
    return "E12" if m in E24[::2] else ("E24" if m in E24 else "non-E")


def write_bom(cond, net_full, opened):
    rows = []
    opened_parts = {p for path in opened for p in path.split("+")}
    for nr in net_full["neurons"]:
        for side in ("neg", "pos"):
            for c in nr[side]:
                for ref, v in zip(c["refs"], c["part_values"]):
                    rows.append({"ref": ref, "neuron": nr["name"], "addsum": nr["addsum"],
                                 "side": side.upper(), "to": c["net"], "value_x1": v,
                                 "value_x10": v * pc.SCALE, "series": e_series(v * pc.SCALE),
                                 "path": "+".join(c["refs"]),
                                 "mounted": ref not in opened_parts})
        rows.append({"ref": f"Rf({nr['addsum']})", "neuron": nr["name"], "addsum": nr["addsum"],
                     "side": "FB", "to": "OUT-NEG", "value_x1": nr["rf"],
                     "value_x10": nr["rf"] * pc.SCALE, "series": e_series(nr["rf"] * pc.SCALE),
                     "path": "Rf", "mounted": True})
        rows.append({"ref": f"R1({nr['diode']})", "neuron": nr["name"], "addsum": nr["diode"],
                     "side": "LOAD", "to": "OUT-GND", "value_x1": 10e3, "value_x10": 10e3,
                     "series": "E12", "path": "ideal-diode load (not scaled)", "mounted": True})
    mounted = [r for r in rows if r["mounted"]]
    with open(pc.OUT / f"bom_{cond}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(mounted)
    weights = [r for r in mounted if r["side"] in ("NEG", "POS")]
    return {"n_mounted": len(mounted), "n_weight_resistors": len(weights),
            "n_opened_parts": len(rows) - len(mounted),
            "max_mounted_ohm": max(r["value_x10"] for r in weights),
            "max_mounted_ref": max(weights, key=lambda r: r["value_x10"])["ref"]}


def main():
    pc.OUT.mkdir(parents=True, exist_ok=True)
    pats = np.load(pc.P1 / "patterns.npz")
    c1 = np.load(pc.P1 / "case_results.npz")
    X = dataset.expand_active(pats["patterns"])
    w = pats["counts"]
    labc = pats["label_counts"]
    r4 = {k: c1[f"4__{k}"] for k in ("pred", "margin")}
    net_full = pc.load_rnd_net()

    R, report = {}, {"conditions": {}}
    for cond in pc.CONDS:
        net, opened = pc.condition_net(cond)
        R[cond] = evaluate(net, X)
        m = metrics(R[cond], r4, w, labc)
        bad = check(m, pc.CFG["expected_table"][cond])
        report["conditions"][cond] = {"opened_paths": opened, "n_opened_paths": len(opened),
                                      "metrics": m, "mismatch_vs_spec": bad,
                                      "bom": write_bom(cond, net_full, opened)}
        with open(pc.OUT / f"python_ideal_{cond}.csv", "w", newline="") as f:
            wr = csv.writer(f)
            cols = [k for k in R[cond] if k not in ("pred", "margin")]
            wr.writerow(["pattern_id", "count", "pred_case4", "pred", "margin_V"] + cols)
            for p in range(len(w)):
                wr.writerow([p, w[p], r4["pred"][p], R[cond]["pred"][p],
                             f"{R[cond]['margin'][p]:.6g}"]
                            + [f"{R[cond][k][p]:.6g}" for k in cols])

    # X0 == case 4 (x10 scaling is exact in the ideal model)
    x0_eq = {k: bool(np.array_equal(R["X0"][f"{k}"], c1[f"4__{k}"]))
             for k in ["pred"] + [f"{n}_{s}" for n in KEYS for s in ("pre", "post", "vp")]}
    x0_maxdiff = max(float(np.abs(R["X0"][f"{n}_{s}"] - c1[f"4__{n}_{s}"]).max())
                     for n in KEYS for s in ("pre", "post", "vp"))
    report["X0_equals_case4"] = {"bitwise": x0_eq, "max_abs_diff_V": x0_maxdiff}

    # layer errors vs X0
    rows = []
    for cond in pc.CONDS[1:]:
        for n in KEYS:
            for s in ("pre", "post"):
                e = R[cond][f"{n}_{s}"] - R["X0"][f"{n}_{s}"]
                mean = float(np.average(e, weights=w))
                sd = float(np.sqrt(np.average((e - mean) ** 2, weights=w)))
                rows.append({"cond": cond, "ref": "X0", "neuron": n, "stage": s, "mean_V": mean,
                             "std_V": sd, "max_abs_V": float(np.abs(e).max())})
    with open(pc.OUT / "layer_error_python_vs_X0.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    report["layer_error_vs_X0"] = rows
    np.savez(pc.OUT / "python_ideal.npz",
             **{f"{c}__{k}": v for c, r in R.items() for k, v in r.items()})
    (pc.OUT / "stepA_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({c: {k: v for k, v in d.items() if k != "opened_paths"}
                      for c, d in report["conditions"].items()}, indent=1))
    print("X0 == case4:", report["X0_equals_case4"])


if __name__ == "__main__":
    main()
