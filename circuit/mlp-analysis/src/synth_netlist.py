"""Synthetic neuron networks (same JSON schema as netlist_extract) for diagnostic cases.

csv   : resistor_values_*_layer{0,1}.csv at full precision, as-built topology
        (negative R -> NEG node, positive R -> POS node, GND 1k on POS, bias row -> VCC).
ideal : a topology that realises the pruned weights exactly, V = V_in_high * (w.x + b).
        With G_n = 1 + Rf * sum(G_neg incl. an optional NEG-GND conductance G_ng) and the
        POS node total conductance G_P, a POS input j gets weight G_n * G_j / G_P, so
          G_j  = w_j * G_P / G_n,  G_pg (POS-GND) = G_P * (1 - W_pos / G_n) >= 0,
        where G_ng is raised just enough that G_n >= W_pos (sum of positive weights).
"""

import numpy as np

import model_ref
import paths

RF = 1000.0
R_GND_POS = 1000.0


def _input_nets(layer, n_rows):
    if layer == 0:
        return [f"IN_{k}" for k in range(1, n_rows)] + ["VCC"]
    return [f"L0_P{k}" for k in range(n_rows - 1)] + ["VCC"]


def _conn(net, ohm, ref):
    return {"net": net, "ohm": float(ohm), "refs": [ref], "part_values": [float(ohm)]}


def _wrap(name, neurons):
    return {
        "name": name, "circuit": name, "source_netlist": None, "rf": RF, "fixes": [],
        "neurons": neurons,
        "comparator": {"ref": "U", "in_plus": "L1_P1", "in_minus": "L1_P0",
                       "supply": ["VCC", "0"], "out": "CLASS"},
        "sources": {},
    }


def from_csv():
    neurons = []
    for layer in (0, 1):
        r = np.loadtxt(paths.repo("resistor_csv", layer=layer), delimiter=",")
        nets = _input_nets(layer, r.shape[0])
        for j in range(r.shape[1]):
            neg, pos = [], [_conn("0", R_GND_POS, "Rgnd")]
            for net, v in zip(nets, r[:, j]):
                if v < 0:
                    neg.append(_conn(net, -v, f"R_{net}"))
                elif v > 0:
                    pos.append(_conn(net, v, f"R_{net}"))
            neurons.append({"name": f"L{layer}_P{j}", "layer": layer, "neg": neg, "pos": pos,
                            "rf": RF})
    return _wrap("csv", neurons)


def ideal():
    w0, b0, w1, b1 = model_ref.load_weights(pruned=True)
    neurons = []
    for layer, (w, b) in enumerate(((w0, b0), (w1, b1))):
        wb = np.vstack([w, b[None, :]])
        nets = _input_nets(layer, wb.shape[0])
        for j in range(wb.shape[1]):
            col = wb[:, j]
            s_neg = -col[col < 0].sum()
            w_pos = col[col > 0].sum()
            g_ng = max(0.0, w_pos - 1.0 - s_neg) / RF
            g_n = 1.0 + s_neg + RF * g_ng
            g_p = 1.0 / RF
            neg = [_conn(net, RF / -v, f"R_{net}") for net, v in zip(nets, col) if v < 0]
            pos = [_conn(net, g_n / (v * g_p), f"R_{net}") for net, v in zip(nets, col) if v > 0]
            if g_ng > 0:
                neg.append(_conn("0", 1.0 / g_ng, "Rng"))
            g_pg = g_p * (1.0 - w_pos / g_n)
            if g_pg > 1e-15:
                pos.append(_conn("0", 1.0 / g_pg, "Rpg"))
            neurons.append({"name": f"L{layer}_P{j}", "layer": layer, "neg": neg, "pos": pos,
                            "rf": RF})
    return _wrap("ideal", neurons)


BUILDERS = {"csv": from_csv, "ideal": ideal}
