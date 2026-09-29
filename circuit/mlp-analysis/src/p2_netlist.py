"""Phase 2: generate LTspice netlists (.op + .step idx) for the E-series circuit (case 4).

Sources
  results/phase1/netlist_rnd.json   which parts belong to the E-series circuit + fixed values
  work/ltspice/<main>.net           node names / series mid-nodes / neuron instances
  work/ltspice/XOR/*.net            sub-circuit bodies (LTspice -netlist of add-sum, ideal-diode,
                                    voltage-follower); flattened to top level so that internal
                                    nodes (super-diode op-amp output) are saved in the .raw
  config/opamps.json                op-amp parameters (UniversalOpAmp2 level2)
Fixes (phase2_notes.md §1): R116 -> 1 mOhm, R75 -> 68k, R81 -> 560k, R100 -> 8k (4.7k + 3.3k).
"""

import argparse
import csv
import json
import re
from collections import defaultdict

import jinja2

import netlist_extract
import paths

PROJECT = paths.PROJECT_ROOT
P1 = PROJECT / "results" / "phase1"
P2 = PROJECT / "results" / "phase2"
LT = PROJECT / "work" / "ltspice"
RUNS = PROJECT / "work" / "p2_runs"
SHARED = {"0", "VCC", "V+", "V-"}
R116_SHORT = 1e-3
VOS_LABEL = {0: "vos0", 1: "vosp", -1: "vosn"}


def fmt_ohm(v):
    for unit, k in (("Meg", 1e6), ("k", 1e3)):
        if v >= k:
            return f"{v / k:g}{unit}"
    if v < 1:
        return f"{v * 1e3:g}m"
    return f"{v:g}"


def read_sub_body(path):
    """Element lines of a stand-alone sub-circuit netlist (LTspice -netlist of add-sum.asc...)."""
    text = path.read_text(encoding="utf-8-sig").replace("\r", "")
    body, params = [], {}
    for line in text.split("\n"):
        line = line.strip()
        if not line or line.startswith("*"):
            continue
        if line.lower().startswith(".param"):
            for p in line.split()[1:]:
                k, v = p.split("=")
                params[k.lower()] = v
            continue
        if line.startswith("."):
            continue
        body.append(line.split())
    return body, params


def flatten(inst, pins, pin_nets, body, params):
    """Expand one sub-circuit instance. Internal nodes -> <inst>_<node>; refs -> <ref>_<inst>."""
    m = dict(zip(pins, pin_nets))

    def node(n):
        n = n.upper()
        return m.get(n, "0" if n == "0" else f"{inst}_{n}")

    out = []
    for tok in body:
        ref = tok[0].split("§")[-1]
        kind = tok[0][0].upper()
        if kind == "X":  # op amp (level2 ...) -> wrapper
            out.append(f"XOA_{inst} {' '.join(node(t) for t in tok[1:6])} opamp")
        elif kind == "R":
            val = tok[3]
            mm = re.fullmatch(r"\{(\w+)\}", val)
            if mm:
                val = params[mm.group(1).lower()]
            out.append(f"{ref}_{inst} {node(tok[1])} {node(tok[2])} {val}")
        elif kind == "D":
            out.append(f"{ref}_{inst} {node(tok[1])} {node(tok[2])} 1N4007")
        else:
            raise ValueError(f"unexpected element in {inst}: {tok}")
    return out


def build_circuit(cfg_cases):
    """Return (resistor lines, neuron lines, comparator line, input nets, info)."""
    net = json.loads((P1 / "netlist_rnd.json").read_text())
    main_net = LT / paths.raw("asc_main").replace(".asc", ".net")
    top, subckts = netlist_extract.read_netlist(main_net)
    by_ref = {e["ref"]: e for e in top}

    # parts of the E-series circuit and their (fixed) values from netlist_rnd.json
    values = {}
    for nr in net["neurons"]:
        for side in ("neg", "pos"):
            for c in nr[side]:
                for ref, v in zip(c["refs"], c["part_values"]):
                    values[ref] = v
    split = defaultdict(float)
    for ref in [r for r in values if re.fullmatch(r"R\d+[a-z]", r)]:
        split[ref[:-1]] += values.pop(ref)
    values.update(split)  # R100a + R100b -> R100 = 8k (composite value)
    fixes = {f["ref"]: f for f in cfg_cases["fixes"].values()}
    for ref in cfg_cases["circuits"]["rnd"]["fixes"]:
        if fixes[ref]["value"] == 0:
            values[ref] = R116_SHORT  # short -> 1 mOhm
    fix_notes = [f"{r}={fmt_ohm(values[r])}" for r in cfg_cases["circuits"]["rnd"]["fixes"]]

    # cross-check: resistors of the E-series half found by connectivity in the .net
    rnd_nodes = {n for nr in net["neurons"] for n in (nr["neg_node"], nr["pos_node"])}
    rnd_nodes |= {nr["name"] for nr in net["neurons"]}
    found, frontier = set(), set(rnd_nodes)
    while frontier:
        n = frontier.pop()
        for e in top:
            if e["kind"] == "R" and n in e["nodes"] and e["ref"] not in found:
                found.add(e["ref"])
                for m in e["nodes"]:
                    if m not in SHARED and not m.startswith("IN_") and m not in rnd_nodes:
                        rnd_nodes.add(m)
                        frontier.add(m)
    # R116 is merged away in the json (short) and the P011 mid node only reaches it via R133
    assert found == set(values), (sorted(found ^ set(values)))

    resistors = [f"{ref} {' '.join(by_ref[ref]['nodes'])} {fmt_ohm(values[ref])}"
                 for ref in sorted(values, key=lambda r: int(r[1:]))]
    input_nets = sorted({n for ref in values for n in by_ref[ref]["nodes"] if n.startswith("IN_")},
                        key=lambda n: int(n[3:]))

    bodies = {k: read_sub_body(LT / "XOR" / f"{k}.net")
              for k in ("add-sum", "ideal-diode", "voltage-follower")}
    neurons = []
    for nr in sorted(net["neurons"], key=lambda n: (n["layer"], n["name"])):
        neurons.append(f"* {nr['name']}: {nr['addsum']} -> {nr['diode']} -> {nr['follower']}")
        for inst in (nr["addsum"], nr["diode"], nr["follower"]):
            e = by_ref[inst]
            sub = subckts[e["model"]]
            body, params = bodies[e["model"]]
            neurons += flatten(inst, sub["pins"], e["nodes"], body, params)

    c = net["comparator"]
    comparator = f"XOA_U1 {c['in_plus']} {c['in_minus']} VCC 0 CLASS opamp"
    info = {"neurons": [{k: nr[k] for k in ("name", "layer", "addsum", "diode", "follower",
                                            "neg_node", "pos_node")} for nr in net["neurons"]],
            "comparator": {"inst": "XOA_U1", "orig_ref": c["ref"], "in_plus": c["in_plus"],
                           "in_minus": c["in_minus"], "out": "CLASS"},
            "resistors": {ref: {"nodes": by_ref[ref]["nodes"], "ohm": values[ref]}
                          for ref in values},
            "inputs": input_nets, "fixes": fix_notes}
    return resistors, neurons, comparator, input_nets, info


def load_patterns():
    with open(P1 / "patterns_phase2.csv") as f:
        rows = list(csv.DictReader(f))
    return [(int(r["pattern_id"]), r["pattern24"]) for r in rows]


def input_lines(input_nets, pats, v_high):
    import dataset
    col = {f"IN_{k}": i for i, k in enumerate(dataset.ACTIVE_PIXELS)}
    lines = []
    for n in input_nets:
        pts = [f"{i + 1},{v_high if p[col[n]] == '1' else 0}" for i, (_, p) in enumerate(pats)]
        chunks = [",".join(pts[i:i + 24]) for i in range(0, len(pts), 24)]
        lines.append(f"V_{n} {n} 0 {{table(idx,\n+ " + ",\n+ ".join(chunks) + ")}")
    return "\n".join(lines).split("\n")


def select_subset(pats, top, rand, seed):
    """First `top` rows of patterns_phase2.csv (smallest case-4 margin) + `rand` random others."""
    import numpy as np
    rng = np.random.default_rng(seed)
    rest = rng.choice(np.arange(top, len(pats)), size=rand, replace=False)
    groups = {p: "top" for p, _ in pats[:top]}
    groups.update({pats[i][0]: "rand" for i in sorted(rest)})
    return pats[:top] + [pats[i] for i in sorted(rest)], groups


def generate(config, vos_sign, n_patterns=None, n_chunks=1, run_name=None, extra_options=(),
             subset=None):
    cfg_cases = json.loads((PROJECT / "config" / "cases.json").read_text())
    ops = json.loads((PROJECT / "config" / "opamps.json").read_text())
    oc = ops["configs"][config]
    d = cfg_cases["defaults"]
    resistors, neurons, comparator, input_nets, info = build_circuit(cfg_cases)
    pats = load_patterns()
    groups = None
    if subset:
        pats, groups = select_subset(pats, *subset)
        n_chunks = len(pats)  # one pattern per job (plain .op)
    if n_patterns:
        pats = pats[:n_patterns]
    run = run_name or f"{config}_{VOS_LABEL[vos_sign]}"
    rdir = RUNS / run
    rdir.mkdir(parents=True, exist_ok=True)
    for old in rdir.glob("chunk_*"):
        old.unlink()
    op = {k: f"{oc[k]:.6g}" for k in ("Avol", "GBW", "Slew", "ilimit", "rail", "Rin")}
    op["Vos"] = f"{vos_sign * oc['vos_max']:.6g}"
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(PROJECT / "templates"),
                             keep_trailing_newline=True, undefined=jinja2.StrictUndefined)
    tpl = env.get_template("mlp_op.cir.j2")
    size = -(-len(pats) // n_chunks)
    manifest = {"config": config, "vos_sign": vos_sign, "op": op, "run": run, "chunks": [],
                "options": list(extra_options), "subset": subset, "groups": groups}
    for ci in range(n_chunks):
        part = pats[ci * size:(ci + 1) * size]
        if not part:
            continue
        name = f"chunk_{ci:04d}" if n_chunks > 999 else f"chunk_{ci:03d}"
        text = tpl.render(
            config=config, vos_label=VOS_LABEL[vos_sign], chunk=name, n_steps=len(part),
            manifest="manifest.json", sources=["netlist_rnd.json", paths.raw("asc_main"),
                                               "XOR/*.net", "opamps.json"],
            fixes=info["fixes"], extra_options=list(extra_options), op=op,
            diode_model=ops["diode_model"], vpos=f"{5:g}", vneg=f"{-1:g}", vcc=f"{d['vcc']:g}",
            vin_high=f"{d['v_in_high']:g}", inputs=input_lines(input_nets, part, d["v_in_high"]),
            resistors=resistors, neurons=neurons, comparator=comparator)
        (rdir / f"{name}.cir").write_text(text)
        manifest["chunks"].append({"name": name, "pattern_ids": [p for p, _ in part]})
    (rdir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (rdir / "circuit_info.json").write_text(json.dumps(info, indent=1))
    return rdir


def write_work_copy():
    """Reference .asc: original with the §2 fixes applied as value changes only."""
    src = paths.absolute("asc_dir") / paths.raw("asc_main")
    text = src.read_text(encoding="utf-8").replace("\r\n", "\n")
    new_vals = {"R116": "1m", "R75": "68k", "R81": "560k", "R100": "8k"}
    blocks = re.split(r"(?=^SYMBOL )", text, flags=re.M)
    done = set()
    for i, b in enumerate(blocks):
        m = re.search(r"^SYMATTR InstName (\S+)$", b, re.M)
        if m and m.group(1) in new_vals:
            ref = m.group(1)
            blocks[i], n = re.subn(r"^SYMATTR Value \S+$", f"SYMATTR Value {new_vals[ref]}", b,
                                   flags=re.M)
            assert n == 1, ref
            done.add(ref)
    assert done == set(new_vals), done
    P2.mkdir(parents=True, exist_ok=True)
    (P2 / "work_copy.asc").write_text("".join(blocks).replace("\n", "\r\n"), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--vos", type=int, choices=(0, 1, -1), default=0)
    ap.add_argument("--n-patterns", type=int, default=None)
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--option", action="append", default=[], help="extra .options, e.g. gmin=1e-10")
    ap.add_argument("--work-copy", action="store_true")
    ap.add_argument("--subset", nargs=3, type=int, metavar=("TOP", "RAND", "SEED"),
                    help="one job per pattern: TOP smallest-margin patterns + RAND random others")
    a = ap.parse_args()
    if a.work_copy:
        write_work_copy()
    rdir = generate(a.config, a.vos, a.n_patterns, a.chunks, a.run_name, a.option,
                    tuple(a.subset) if a.subset else None)
    print(rdir)


if __name__ == "__main__":
    main()
