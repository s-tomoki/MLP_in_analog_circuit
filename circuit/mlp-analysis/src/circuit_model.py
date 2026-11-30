"""Ideal op-amp static model of the extracted neuron network (vectorised over patterns).

add-sum : V_P   = sum_j G_j V_j / sum_j G_j          (POS node, incl. GND/VCC resistors)
          V_out = V_P - Rf * sum_i G_i (V_i - V_P)   (NEG node)
          clipped to [V-, V+]
ReLU    : ideal super-diode + follower, max(0, V_out)
"""

import numpy as np

TIE = -1


def _rail(v, default):
    return default if v is None else float(v)


def evaluate(net, pixels, rails, impedance_scale=1.0, vcc=3.3, v_in_high=3.3, input_map=None):
    """pixels: (n, 49) in {0,1}. rails: {'vpos','vneg'} (None = infinite).

    input_map: {"IN_13": 1} drives net IN_13 from pixel 1 instead of pixel 13.
    Returns dict name -> arrays (vp, pre_raw, pre, post, clip) and 'order'.
    """
    vpos, vneg = _rail(rails.get("vpos"), np.inf), _rail(rails.get("vneg"), -np.inf)
    n = pixels.shape[0]
    input_map = {k.upper(): v for k, v in (input_map or {}).items()}
    volts = {"0": np.zeros(n), "VCC": np.full(n, vcc)}
    for k in range(1, 50):
        src = input_map.get(f"IN_{k}", k)
        volts[f"IN_{k}"] = pixels[:, src - 1] * v_in_high

    res = {}
    for layer in sorted({nr["layer"] for nr in net["neurons"]}):
        for nr in (x for x in net["neurons"] if x["layer"] == layer):
            gp = np.array([1.0 / (c["ohm"] * impedance_scale) for c in nr["pos"]])
            vp = sum(g * volts[c["net"]] for g, c in zip(gp, nr["pos"])) / gp.sum()
            rf = nr["rf"] * impedance_scale
            ineg = sum((volts[c["net"]] - vp) / (c["ohm"] * impedance_scale) for c in nr["neg"])
            pre_raw = vp - rf * ineg
            pre = np.clip(pre_raw, vneg, vpos)
            clip = np.where(pre_raw > vpos, 1, np.where(pre_raw < vneg, -1, 0))
            post = np.maximum(pre, 0.0)
            res[nr["name"]] = {"vp": vp, "pre_raw": pre_raw, "pre": pre, "post": post,
                               "clip": clip}
        for nr in (x for x in net["neurons"] if x["layer"] == layer):
            volts[nr["name"]] = res[nr["name"]]["post"]

    c = net["comparator"]
    vplus, vminus = volts[c["in_plus"]], volts[c["in_minus"]]
    res["_class"] = np.where(vplus > vminus, 1, np.where(vplus < vminus, 0, TIE))
    res["_margin"] = vplus - vminus
    return res


def neuron_names(net):
    """Names ordered hidden P0, P1, output P0, P1."""
    return [nr["name"] for nr in sorted(net["neurons"], key=lambda x: (x["layer"], x["name"]))]
