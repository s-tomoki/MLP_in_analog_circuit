"""Parse the LTspice netlist and extract the per-neuron resistor network.

Each neuron = add-sum -> ideal-diode -> voltage-follower. The neuron is named after the
follower output net (L0_P0, L0_P1_RND, ...). For each add-sum we list the resistors on
its NEG (inverting sum) and POS (passive weighted average) nodes, after
  1. applying netlist fixes from config/cases.json (value 0 = short),
  2. merging two-resistor series chains (intermediate node touched by exactly 2 resistors).
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import paths
import synth_netlist

SI = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "k": 1e3, "meg": 1e6, "g": 1e9}


def parse_value(s: str) -> float:
    m = re.fullmatch(r"([0-9.]+(?:e[-+]?\d+)?)(meg|[fpnumkg])?.*", s.strip().lower())
    if not m:
        raise ValueError(f"cannot parse value {s!r}")
    return float(m.group(1)) * SI.get(m.group(2) or "", 1.0)


def norm(net: str) -> str:
    """LTspice nets are case-insensitive."""
    return net.upper()


def read_netlist(path: Path):
    """Return (top-level elements, subckt dict). Element = dict(ref, kind, nodes, value/model)."""
    text = path.read_text(encoding="utf-8-sig", errors="strict").replace("\r", "")
    top, subckts, cur = [], {}, None
    for line in text.split("\n"):
        line = line.strip()
        if not line or line.startswith("*"):
            continue
        tok = line.split()
        if tok[0].lower() == ".subckt":
            cur = {"name": tok[1], "pins": [norm(t) for t in tok[2:]], "elems": [], "params": {}}
            subckts[tok[1].lower()] = cur
            continue
        if tok[0].lower() == ".ends":
            cur = None
            continue
        if tok[0].lower() == ".param" and cur is not None:
            for p in " ".join(tok[1:]).split():
                k, v = p.split("=")
                cur["params"][k.lower()] = parse_value(v)
            continue
        if tok[0].startswith("."):
            continue
        ref = tok[0].split("§")[-1]  # LTspice writes hierarchical instances as X§<name>
        kind = tok[0][0].upper()
        if kind == "R":
            e = {"ref": ref, "kind": "R", "nodes": [norm(tok[1]), norm(tok[2])], "raw": tok[3]}
        elif kind == "V":
            e = {"ref": ref, "kind": "V", "nodes": [norm(tok[1]), norm(tok[2])],
                 "value": " ".join(tok[3:])}
        elif kind == "X":
            # subckt instance: pins then model name (first token that is not a net-like pin)
            model_i = next(i for i, t in enumerate(tok[1:], 1)
                           if t.lower() in ("add-sum", "ideal-diode", "voltage-follower", "level2"))
            e = {"ref": ref, "kind": "X", "nodes": [norm(t) for t in tok[1:model_i]],
                 "model": tok[model_i].lower()}
        else:
            e = {"ref": ref, "kind": kind, "nodes": [norm(t) for t in tok[1:3]], "raw": line}
        (cur["elems"] if cur is not None else top).append(e)
    return top, subckts


def apply_fixes(elems, fixes):
    """Apply {ref, value[, split]} fixes.

    value 0 shorts the resistor (its two nodes are merged); otherwise the value is replaced,
    and `split` replaces the part by a series chain of the given values (R100a, R100b, ...).
    """
    elems = [dict(e) for e in elems]
    log = []
    for fx in fixes:
        e = next(e for e in elems if e["ref"] == fx["ref"])
        if fx["value"] == 0:
            a, b = e["nodes"]
            keep, drop = (a, b) if not a.startswith("P") else (b, a)
            elems.remove(e)
            for o in elems:
                o["nodes"] = [keep if n == drop else n for n in o["nodes"]]
            log.append({**fx, "original": e["raw"], "shorted": [a, b], "merged_into": keep})
        else:
            log.append({**fx, "original": e["raw"], "nodes": e["nodes"]})
            e["raw"] = str(fx["value"])
            if "split" in fx:
                assert abs(sum(fx["split"]) - fx["value"]) < 1e-9, fx
                e["split"] = fx["split"]
    return elems, log


def merge_series(elems):
    """Merge resistor pairs sharing a node that nothing else touches."""
    elems = [dict(e, parts=[e["ref"]] if e["kind"] == "R" else None) for e in elems]
    for e in elems:
        if e["kind"] == "R":
            e["ohm"] = parse_value(e["raw"])
            e["part_values"] = [e["ohm"]]
            if "split" in e:
                e["parts"] = [f"{e['ref']}{chr(97 + i)}" for i in range(len(e["split"]))]
                e["part_values"] = [float(v) for v in e["split"]]
    while True:
        deg = defaultdict(list)
        for e in elems:
            for n in e["nodes"]:
                deg[n].append(e)
        cand = [n for n, es in deg.items()
                if n != "0" and len(es) == 2 and all(x["kind"] == "R" for x in es)]
        if not cand:
            return elems
        n = cand[0]
        r1, r2 = deg[n]
        other = [m for m in r1["nodes"] if m != n] + [m for m in r2["nodes"] if m != n]
        new = {"ref": f"{r1['ref']}+{r2['ref']}", "kind": "R", "nodes": other,
               "ohm": r1["ohm"] + r2["ohm"], "parts": r1["parts"] + r2["parts"],
               "part_values": r1["part_values"] + r2["part_values"], "via": n,
               "raw": f"{r1['raw']}+{r2['raw']}"}
        elems = [e for e in elems if e is not r1 and e is not r2] + [new]


def extract(name: str, circuit: str, net_path: Path, fixes):
    """circuit: 'rnd' or 'exact' (which half of the schematic); name: variant name."""
    top, subckts = read_netlist(net_path)
    rf = subckts["add-sum"]["params"]["r"]
    elems, fix_log = apply_fixes(top, fixes)
    elems = merge_series(elems)

    xs = [e for e in elems if e["kind"] == "X"]
    by_in = {e["nodes"][0]: e for e in xs if e["model"] in ("ideal-diode", "voltage-follower")}

    neurons = []
    for a in (e for e in xs if e["model"] == "add-sum"):
        neg, pos, vp, vn, out = a["nodes"]
        diode = by_in[out]
        foll = by_in[diode["nodes"][3]]
        nname = foll["nodes"][3]
        is_rnd = nname.endswith("_RND")
        if is_rnd != (circuit == "rnd"):
            continue

        def conns(node):
            rs = [e for e in elems if e["kind"] == "R" and node in e["nodes"]]
            return sorted(
                ({"net": next(m for m in r["nodes"] if m != node), "ohm": r["ohm"],
                  "refs": r["parts"], "part_values": r["part_values"]} for r in rs),
                key=lambda c: (c["net"] not in ("VCC", "0"), c["net"]),
            )

        neurons.append({
            "name": nname, "layer": int(nname[1]), "addsum": a["ref"], "diode": diode["ref"],
            "follower": foll["ref"], "neg_node": neg, "pos_node": pos,
            "neg": conns(neg), "pos": conns(pos), "rf": rf,
        })
    neurons.sort(key=lambda n: n["name"])

    comps = [e for e in xs if e["model"] == "level2"
             and (e["nodes"][4].endswith("_RND") == (circuit == "rnd"))]
    comp = comps[0]
    return {
        "name": name,
        "circuit": circuit,
        "source_netlist": str(net_path.name),
        "rf": rf,
        "fixes": fix_log,
        "neurons": neurons,
        "comparator": {"ref": comp["ref"], "in_plus": comp["nodes"][0],
                       "in_minus": comp["nodes"][1], "supply": comp["nodes"][2:4],
                       "out": comp["nodes"][4]},
        "sources": {e["ref"]: {"nodes": e["nodes"], "value": e["value"]}
                    for e in elems if e["kind"] == "V"},
    }


def main():
    cfg = json.loads((paths.PROJECT_ROOT / "config" / "cases.json").read_text())
    net = paths.project("work_dir") / "ltspice" / paths.raw("asc_main").replace(".asc", ".net")
    out = paths.project("output_dir")
    out.mkdir(parents=True, exist_ok=True)
    for name, c in cfg["circuits"].items():
        if "source" in c:
            d = synth_netlist.BUILDERS[c["source"]]()
        else:
            d = extract(name, c["select"], net, [cfg["fixes"][f] for f in c["fixes"]])
        d["desc"] = c["desc"]
        (out / f"netlist_{name}.json").write_text(json.dumps(d, indent=1))
        print(f"wrote netlist_{name}.json: {len(d['neurons'])} neurons")


if __name__ == "__main__":
    main()
