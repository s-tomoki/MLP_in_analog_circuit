"""Phase 6 (copied from phase5/src/p5_netlist.py and extended): --all (all 4153 patterns in
--chunks .step chunks) and --fill-from RUN/CHUNK (one .op per pattern of a timed-out chunk).

Phase 5 docstring: (copied from phase4/src/p4_netlist.py and extended): X2 + noD1 fixed, supply as
variables (+5/-0.5 V), comparator removed, op-amp sub-circuit swapped per model config
(phase5/config/opamps_p5.json): 'u' = UniversalOpAmp2 level2, 'v' = vendor macro model
(NJU7043_s with VOS mapped to the unified sign; MCP6001 + series Vos source wrapper).
Optional numerical aid: --r-aux adds 10 MOhm from each super-diode op-amp output to GND.

Phase 4 docstring: (copied from phase3/src/p3_netlist.py and extended): `diode_variant` = full | noD1.

noD1 removes D1 (GND -> op-amp output clamp) from the ideal-diode body (D2 and R1 kept); the
reference sub-circuit `ideal_diode_noD1` is written into the netlist, and the flattened
instances use the same body. Patterns: the Phase 3 common 100 patterns, either in one .step
chunk or one plain .op per pattern. No all-High point (not needed in Phase 4).

Phase 3 docstring: (copied from src/p2_netlist.py and extended): x10 scaling + opened paths.

Additions vs Phase 2: `scale` multiplies every weight/bias resistor and Rf (.param R), the
ideal-diode load R1 (10k) is not scaled, parts listed in `open_parts` are not emitted, and an
extra single-point netlist `allhigh.cir` (all 24 pixels High) is written for the pixel-current
report (not part of the statistics).

Original docstring (Phase 2): generate LTspice netlists (.op + .step idx) for the E-series circuit (case 4).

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
import shutil
from collections import defaultdict

import jinja2

import p6_common as p6  # noqa: I001  (sets sys.path for Phase 1-5 modules)
import p5_common as p5  # noqa: I001
import p4_common as p4c  # noqa: I001
import p3_common as pc  # noqa: I001
import netlist_extract
import paths

PROJECT = paths.PROJECT_ROOT
P1 = PROJECT / "results" / "phase1"
P2 = PROJECT / "results" / "phase2"
LT = PROJECT / "work" / "ltspice"
RUNS = p6.RUNS6
R_AUX = [None]
PARAM_OVERRIDE = []
P4 = p5.P5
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


def flatten(inst, pins, pin_nets, body, params, scale=1):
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
            if mm:  # Rf = {R} (.param R=1k) -> scaled; fixed values (ideal-diode R1) unchanged
                val = fmt_ohm(netlist_extract.parse_value(params[mm.group(1).lower()]) * scale)
            out.append(f"{ref}_{inst} {node(tok[1])} {node(tok[2])} {val}")
        elif kind == "D":
            out.append(f"{ref}_{inst} {node(tok[1])} {node(tok[2])} 1N4007")
        else:
            raise ValueError(f"unexpected element in {inst}: {tok}")
    return out


def build_circuit(cfg_cases, scale=1, open_parts=(), diode_variant="full"):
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

    # x10 scaling (the R116 short stays a short) and removal of opened parts
    split_parts = {"R100": ("R100a", "R100b")}
    opened = set(open_parts)
    for ref, parts in split_parts.items():
        assert not (opened & set(parts)), "opening a split part is not supported"
    values = {ref: (v if ref == "R116" else v * scale) for ref, v in values.items()
              if ref not in opened}
    assert opened <= found, opened - found
    resistors = [f"{ref} {' '.join(by_ref[ref]['nodes'])} {fmt_ohm(values[ref])}"
                 for ref in sorted(values, key=lambda r: int(r[1:]))]
    input_nets = sorted({n for ref in values for n in by_ref[ref]["nodes"] if n.startswith("IN_")},
                        key=lambda n: int(n[3:]))

    bodies = {k: read_sub_body(LT / "XOR" / f"{k}.net")
              for k in ("add-sum", "ideal-diode", "voltage-follower")}
    if diode_variant == "noD1":
        body, params = bodies["ideal-diode"]
        kept = [t for t in body if t[0].split("§")[-1] != "D1"]
        assert len(kept) == len(body) - 1, "D1 not found in ideal-diode body"
        bodies["ideal-diode"] = (kept, params)
    else:
        assert diode_variant == "full", diode_variant
    ref_lines = []
    for t in bodies["ideal-diode"][0]:
        ref, kind = t[0].split("§")[-1], t[0][0].upper()
        if kind == "X":
            ref_lines.append(f"X{ref} {' '.join(t[1:6])} opamp")
        elif kind == "D":
            ref_lines.append(f"{ref} {t[1]} {t[2]} 1N4007")
        else:
            ref_lines.append(" ".join(t))
    info_body = {"ideal-diode": ref_lines}
    neurons = []
    for nr in sorted(net["neurons"], key=lambda n: (n["layer"], n["name"])):
        neurons.append(f"* {nr['name']}: {nr['addsum']} -> {nr['diode']} -> {nr['follower']}")
        for inst in (nr["addsum"], nr["diode"], nr["follower"]):
            e = by_ref[inst]
            sub = subckts[e["model"]]
            body, params = bodies[e["model"]]
            neurons += flatten(inst, sub["pins"], e["nodes"], body, params, scale)
            if R_AUX[0] and e["model"] == "ideal-diode":  # numerical aid only (Phase 5 §4 Step 3)
                neurons.append(f"RAUX_{inst} {inst}_N001 0 {R_AUX[0]}")

    c = net["comparator"]
    comparator = f"XOA_U1 {c['in_plus']} {c['in_minus']} VCC 0 CLASS opamp"
    info = {"neurons": [{k: nr[k] for k in ("name", "layer", "addsum", "diode", "follower",
                                            "neg_node", "pos_node")} for nr in net["neurons"]],
            "comparator": {"inst": "XOA_U1", "orig_ref": c["ref"], "in_plus": c["in_plus"],
                           "in_minus": c["in_minus"], "out": "CLASS"},
            "resistors": {ref: {"nodes": by_ref[ref]["nodes"], "ohm": values[ref]}
                          for ref in values},
            "inputs": input_nets, "fixes": fix_notes, "scale": scale,
            "diode_variant": diode_variant, "ideal_diode_body": info_body["ideal-diode"],
            "opened_parts": sorted(opened)}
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


def select_subset(pats, top, rand, seed, pool_top=500, pool_rand=500):
    """Nested subsets of the Phase 2 fallback set (top 500 + 500 random, seed 0).

    The random draw is always rng.choice(arange(pool_top, n), pool_rand) with the given seed;
    the first `rand` draws (in draw order) and the first `top` rows (smallest case-4 margin)
    are used. With top=rand=500 this is exactly the Phase 2 selection; top=rand=50 gives a
    100-pattern subset contained in it.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    draw = rng.choice(np.arange(pool_top, len(pats)), size=pool_rand, replace=False)[:rand]
    groups = {p: "top" for p, _ in pats[:top]}
    groups.update({pats[i][0]: "rand" for i in sorted(draw)})
    return pats[:top] + [pats[i] for i in sorted(draw)], groups


def opamp_definition(oc, vos_sign):
    """(op dict for the manifest, netlist lines defining subckt `opamp`, lib files to copy)."""
    vos = vos_sign * oc["vos_max"] * (oc["vos_sign_to_param"] or 0)
    if oc["kind"] == "u":
        op = {k: f"{oc[k]:.6g}" for k in ("Avol", "GBW", "Slew", "ilimit", "rail", "Rin")}
        op["Vos"] = f"{vos:.6g}"
        return op, [".include UniversalOpAmp2.lib",
                    "* --- op amp: UniversalOpAmp2 level2, pins In+ In- V+ V- OUT ---",
                    ".subckt opamp inp inn vp vn out",
                    f"X1 inp inn vp vn out level2 params: Avol={op['Avol']} GBW={op['GBW']} "
                    f"Slew={op['Slew']} ilimit={op['ilimit']} rail={op['rail']} Vos={op['Vos']} "
                    f"Rin={op['Rin']}",
                    ".ends opamp"], []
    assert oc["kind"] == "v" and oc["subckt"], f"vendor model not available: {oc}"
    lib = PROJECT / oc["lib"]
    libs = [lib] + ([PROJECT / "phase5" / "models" / "MCP6001.txt"]
                    if oc["subckt"] == "MCP6002V" else [])
    op = {"subckt": oc["subckt"], oc["vos_param"]: f"{vos:.6g}"}
    return op, [f".include {lib.name}",
                f"* --- op amp: vendor macro model {oc['subckt']} (pins In+ In- V+ V- OUT) ---",
                f"* unified Vos sign {vos_sign:+d} x {oc['vos_max']:g} V -> "
                f"{oc['vos_param']}={vos:.6g} (sign factor {oc['vos_sign_to_param']:+d})",
                ".subckt opamp inp inn vp vn out",
                f"X1 inp inn vp vn out {oc['subckt']} params: {oc['vos_param']}={vos:.6g}",
                ".ends opamp"], libs


def generate(config, vos_sign, cond, n_patterns=None, n_chunks=1, run_name=None,
             extra_options=(), subset=None, pattern_ids=None, diode_variant="noD1",
             per_pattern=False):
    cfg_cases = json.loads((PROJECT / "config" / "cases.json").read_text())
    ops = json.loads((PROJECT / "config" / "opamps.json").read_text())  # diode model only
    oc = p5.OPAMPS[config]
    d = cfg_cases["defaults"]
    net, opened_paths = pc.condition_net(cond)  # asserts the spec's list of opened parts
    open_parts = [p for path in opened_paths for p in path.split("+")]
    resistors, neurons, comparator, input_nets, info = build_circuit(
        cfg_cases, pc.SCALE, open_parts, diode_variant)
    info["cond"] = cond
    info["opened_paths"] = opened_paths
    pats = load_patterns()
    groups = None
    if subset:
        pats, groups = select_subset(pats, *subset)
        n_chunks = len(pats)  # one pattern per job (plain .op)
    if pattern_ids is not None:  # explicit list (common 100): one .step chunk or one .op each
        keep = set(pattern_ids)
        pats = [p for p in pats if p[0] in keep]
        n_chunks = len(pats) if per_pattern else max(1, n_chunks)
        _, grp = p4c.core_patterns()
        groups = {p: grp.get(p) for p, _ in pats}
    if n_patterns:
        pats = pats[:n_patterns]
    run = run_name or f"{config}_{cond}_{VOS_LABEL[vos_sign]}"
    rdir = RUNS / run
    rdir.mkdir(parents=True, exist_ok=True)
    for old in [*rdir.glob("chunk_*"), *rdir.glob("allhigh*")]:
        old.unlink()
    op, opamp_block, libs = opamp_definition(oc, vos_sign)
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(P4 / "templates"),
                             keep_trailing_newline=True, undefined=jinja2.StrictUndefined)
    tpl = env.get_template("mlp_op_p5.cir.j2")
    size = -(-len(pats) // n_chunks)
    manifest = {"config": config, "cond": cond, "scale": pc.SCALE, "opened": opened_paths,
                "diode_variant": diode_variant, "per_pattern": per_pattern,
                "vos_sign": vos_sign, "op": op, "run": run, "chunks": [],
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
            diode_model=ops["diode_model"], vpos=f"{p5.VPOS:g}", vneg=f"{p5.VNEG:g}", vcc=f"{d['vcc']:g}",
            vin_high=f"{d['v_in_high']:g}", inputs=input_lines(input_nets, part, d["v_in_high"]),
            resistors=resistors, neurons=neurons, comparator=comparator, scale=pc.SCALE,
            cond=cond, opened=opened_paths, diode_variant=diode_variant,
            diode_subckt=info["ideal_diode_body"], opamp_block=opamp_block)
        (rdir / f"{name}.cir").write_text(text)
        manifest["chunks"].append({"name": name, "pattern_ids": [p for p, _ in part]})
    for lib in libs:
        shutil.copy2(lib, rdir / lib.name)
    manifest["model"] = {"config": config, "kind": oc["kind"], "op": op, "r_aux": R_AUX[0]}
    (rdir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (rdir / "circuit_info.json").write_text(json.dumps(info, indent=1))
    return rdir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(p5.OPAMPS))
    ap.add_argument("--vos", type=int, choices=(0, 1, -1), default=0)
    ap.add_argument("--all", action="store_true", help="all 4153 patterns (default: common 100)")
    ap.add_argument("--chunks", type=int, default=p6.CHUNKS)
    ap.add_argument("--per-pattern", action="store_true", help="one plain .op per pattern")
    ap.add_argument("--fill-from", default=None, help="RUN/CHUNK: one .op per pattern of that chunk")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--option", action="append", default=[], help="extra .options, e.g. gmin=1e-10")
    a = ap.parse_args()
    if a.fill_from:
        run, chunk = a.fill_from.split("/")
        man = json.loads((RUNS / run / "manifest.json").read_text())
        ids = next(c["pattern_ids"] for c in man["chunks"] if c["name"] == chunk)
        per_pattern, chunks = True, 1
    elif a.all:
        ids = [p for p, _ in load_patterns()]
        per_pattern, chunks = a.per_pattern, a.chunks
    else:
        ids, _ = p4c.core_patterns()
        per_pattern, chunks = a.per_pattern, 1
    rdir = generate(a.config, a.vos, p5.COND, None, chunks, a.run_name, a.option, None, ids,
                    "noD1", per_pattern)
    print(rdir)


if __name__ == "__main__":
    main()
