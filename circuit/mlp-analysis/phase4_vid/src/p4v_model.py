"""Ideal op-amp static model with differential input voltages (copy of src/circuit_model.evaluate, extended).

add-sum : V_P     = sum_j G_pj V_j / sum_j G_pj
          V_ideal = V_P - Rf * sum_i G_ni (V_i - V_P)
          V_out   = clip(V_ideal, sat_low, sat_high)
          V_N     = (sum_i G_ni V_i + G_f V_out) / (sum_i G_ni + G_f)
          VID     = V_P - V_N = beta (V_ideal - V_out),  beta = G_f / (sum_i G_ni + G_f)
diode   : (no D1) in+ = V_out, in- = output node; V_out < 0 -> D2 off, node = 0 V via R1 -> VID = V_out
follower: in+ = max(V_out, 0), feedback always closed -> VID = 0 (upper-saturation flagged)
comparator (reference): VID = V(L1_P1) - V(L1_P0)
"""

import numpy as np

import circuit_model

TIE = circuit_model.TIE


def neuron_constants(nr, scale):
    """Scalar conductances / Thevenin resistances of one add-sum (after scaling)."""
    gp = np.array([1.0 / (c["ohm"] * scale) for c in nr["pos"]])
    gn = np.array([1.0 / (c["ohm"] * scale) for c in nr["neg"]])
    gf = 1.0 / (nr["rf"] * scale)
    return {"gp": gp, "gn": gn, "sum_gp": float(gp.sum()), "sum_gn": float(gn.sum()), "gf": gf,
            "beta": gf / (gn.sum() + gf), "rth_p": 1.0 / gp.sum(), "rth_n": 1.0 / (gn.sum() + gf)}


def evaluate(net, pixels, sat_low, sat_high, scale, vcc=3.3, v_in_high=3.3):
    """pixels: (n, 49) in {0,1}. Returns dict name -> arrays/scalars, plus '_class', '_margin', '_comp_vid'."""
    n = pixels.shape[0]
    volts = {"0": np.zeros(n), "VCC": np.full(n, vcc)}
    for k in range(1, 50):
        volts[f"IN_{k}"] = pixels[:, k - 1] * v_in_high

    res = {}
    for layer in sorted({nr["layer"] for nr in net["neurons"]}):
        for nr in (x for x in net["neurons"] if x["layer"] == layer):
            k = neuron_constants(nr, scale)
            vp = sum(g * volts[c["net"]] for g, c in zip(k["gp"], nr["pos"])) / k["sum_gp"]
            rf = nr["rf"] * scale
            ineg = sum(g * (volts[c["net"]] - vp) for g, c in zip(k["gn"], nr["neg"]))
            v_ideal = vp - rf * ineg
            v_out = np.clip(v_ideal, sat_low, sat_high)
            sat = np.where(v_ideal > sat_high, 1, np.where(v_ideal < sat_low, -1, 0))
            sum_gv = sum(g * volts[c["net"]] for g, c in zip(k["gn"], nr["neg"]))
            vn = (sum_gv + k["gf"] * v_out) / (k["sum_gn"] + k["gf"])
            post = np.maximum(v_out, 0.0)
            res[nr["name"]] = {
                **{kk: v for kk, v in k.items() if kk not in ("gp", "gn")},
                "vp": vp, "vn": vn, "v_ideal": v_ideal, "v_out": v_out, "sat": sat, "post": post,
                "vid_addsum": k["beta"] * (v_ideal - v_out),
                "vid_addsum_direct": vp - vn,
                "vid_diode": np.where(v_out < 0, v_out, 0.0),
                "vid_follower": np.zeros(n),
                "follower_sat_hi": post > sat_high,
            }
        for nr in (x for x in net["neurons"] if x["layer"] == layer):
            volts[nr["name"]] = res[nr["name"]]["post"]

    c = net["comparator"]
    vplus, vminus = volts[c["in_plus"]], volts[c["in_minus"]]
    res["_class"] = np.where(vplus > vminus, 1, np.where(vplus < vminus, 0, TIE))
    res["_margin"] = vplus - vminus
    res["_comp_vid"] = vplus - vminus
    return res


def neuron_names(net):
    return circuit_model.neuron_names(net)
