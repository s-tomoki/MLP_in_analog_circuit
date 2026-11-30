"""Step 2: extract netlists, check against the pre-analysis table (§3), regression test."""

import json

import numpy as np

import circuit_model
import netlist_extract
import paths
from step1_check import load_pwl_patterns

# §3 connection table (rnd, series merged, R116 fixed). Pixels only unless noted.
EXPECTED_RND = {
    "L0_P0_RND": {"neg_pixels": [10, 11, 12, 16, 17, 20, 23, 24, 26, 27, 30, 31, 33, 34, 37, 40],
                  "pos_pixels": [13, 18, 19, 25, 32, 38, 39],
                  "neg_other": {}, "pos_other": {"VCC": 10e3, "0": 1e3}},
    "L0_P1_RND": {"neg": {"IN_13": 68e3, "IN_25": 3.0e3, "IN_32": 4.7e3},
                  "pos_n_pixels": 21, "pos_other": {"VCC": 6.8e3, "0": 1e3}},
    "L1_P0_RND": {"neg": {"L0_P0_RND": 680, "VCC": 4.7e3},
                  "pos": {"L0_P1_RND": 1e3, "0": 1e3}},
    "L1_P1_RND": {"neg": {"L0_P1_RND": 1.5e3},
                  "pos": {"L0_P0_RND": 680, "VCC": 6.8e3, "0": 1e3}},
}
ACTIVE = [10, 11, 12, 13, 16, 17, 18, 19, 20, 23, 24, 25, 26, 27,
          30, 31, 32, 33, 34, 37, 38, 39, 40, 41]

# §3 regression values: t -> rails -> (h0, h1, o0, o1), pre-activation, rnd circuit
REG_RND = {
    0: {"inf": (-1.758, 2.198, 2.247, -1.156), "pm5": (-1.758, 2.198, 2.247, -1.156),
        "p5m1": (-1.000, 2.198, 2.247, -1.000)},
    5: {"inf": (-0.536, 1.242, 0.965, -0.519), "pm5": (-0.536, 1.242, 0.965, -0.519),
        "p5m1": (-0.536, 1.242, 0.965, -0.519)},
    11: {"inf": (2.881, -1.578, -4.939, 3.007), "pm5": (2.881, -1.578, -4.939, 3.007),
         "p5m1": (2.881, -1.000, -1.000, 3.007)},
    17: {"inf": (0.627, 0.225, -1.322, 0.746), "pm5": (0.627, 0.225, -1.322, 0.746),
         "p5m1": (0.627, 0.225, -1.000, 0.746)},
}
REG_EXACT_HIDDEN = {0: (-1.625, 2.170), 11: (2.930, -1.596)}
RAILS = {"inf": {"vpos": None, "vneg": None}, "pm5": {"vpos": 5, "vneg": -5},
         "p5m1": {"vpos": 5, "vneg": -1}}
TOL = 1e-3


def by_net(conns):
    return {c["net"]: c["ohm"] for c in conns}


def pixels_of(conns):
    return sorted(int(c["net"][3:]) for c in conns if c["net"].startswith("IN_"))


def check_table(net):
    problems = []
    nr = {n["name"]: n for n in net["neurons"]}

    def expect(cond, msg):
        if not cond:
            problems.append(msg)

    e = EXPECTED_RND["L0_P0_RND"]
    n = nr["L0_P0_RND"]
    expect(pixels_of(n["neg"]) == e["neg_pixels"], f"L0_P0 NEG pixels {pixels_of(n['neg'])}")
    expect(pixels_of(n["pos"]) == e["pos_pixels"], f"L0_P0 POS pixels {pixels_of(n['pos'])}")
    for k, v in e["pos_other"].items():
        expect(np.isclose(by_net(n["pos"]).get(k, np.nan), v), f"L0_P0 POS {k}")
    n = nr["L0_P1_RND"]
    e = EXPECTED_RND["L0_P1_RND"]
    expect(by_net(n["neg"]).keys() == e["neg"].keys()
           and all(np.isclose(by_net(n["neg"])[k], v) for k, v in e["neg"].items()),
           f"L0_P1 NEG {by_net(n['neg'])}")
    expect(len(pixels_of(n["pos"])) == e["pos_n_pixels"], "L0_P1 POS pixel count")
    for k, v in e["pos_other"].items():
        expect(np.isclose(by_net(n["pos"]).get(k, np.nan), v), f"L0_P1 POS {k}")
    for name in ("L1_P0_RND", "L1_P1_RND"):
        e, n = EXPECTED_RND[name], nr[name]
        for side in ("neg", "pos"):
            got = by_net(n[side])
            expect(got.keys() == e[side].keys()
                   and all(np.isclose(got[k], v) for k, v in e[side].items()),
                   f"{name} {side} {got}")
    used = sorted({p for n in net["neurons"] for s in ("neg", "pos") for p in pixels_of(n[s])})
    expect(used == ACTIVE, f"active pixels {used}")
    return problems


def regression(nets):
    pwl = load_pwl_patterns()
    rows, worst = [], 0.0
    for t, per_rail in REG_RND.items():
        for rk, exp in per_rail.items():
            r = circuit_model.evaluate(nets["rnd_asdrawn"], pwl[[t]], RAILS[rk])
            rf = circuit_model.evaluate(nets["rnd"], pwl[[t]], RAILS[rk])
            keys = ("L0_P0_RND", "L0_P1_RND", "L1_P0_RND", "L1_P1_RND")
            got = [r[k]["pre"][0] for k in keys]
            fixed = [rf[k]["pre"][0] for k in keys]
            err = np.max(np.abs(np.array(got) - exp))
            worst = max(worst, err)
            rows.append({"circuit": "rnd_asdrawn", "t": t, "rails": rk,
                         "got": [round(float(g), 4) for g in got], "expected": exp,
                         "max_abs_err_V": float(err),
                         "rnd_all_fixes": [round(float(g), 4) for g in fixed]})
    for t, exp in REG_EXACT_HIDDEN.items():
        r = circuit_model.evaluate(nets["exact_asdrawn"], pwl[[t]], RAILS["inf"])
        got = [r[k]["pre"][0] for k in ("L0_P0", "L0_P1")]
        err = np.max(np.abs(np.array(got) - exp))
        worst = max(worst, err)
        rows.append({"circuit": "exact_asdrawn", "t": t, "rails": "inf",
                     "got": [round(float(g), 4) for g in got], "expected": exp,
                     "max_abs_err_V": float(err)})
    return rows, worst


def main():
    netlist_extract.main()
    out = paths.project("output_dir")
    nets = {c: json.loads((out / f"netlist_{c}.json").read_text())
            for c in ("rnd", "rnd_asdrawn", "exact", "exact_asdrawn")}

    for c, net in nets.items():
        if c.endswith("_asdrawn"):
            continue
        print(f"\n=== {c} (Rf={net['rf']:g}, comparator {net['comparator']})")
        for n in net["neurons"]:
            print(f"{n['addsum']:>4} -> {n['name']}")
            for side in ("neg", "pos"):
                s = ", ".join(
                    f"{x['net']}={x['ohm']:g}" + (f"[{'+'.join(x['refs'])}]" if len(x['refs']) > 1
                                                   else "")
                    for x in n[side])
                print(f"   {side.upper()}: {s}")
        print("fixes:", net["fixes"])

    problems = check_table(nets["rnd_asdrawn"]) + [f"(rnd) {p}" for p in check_table(nets["rnd"])]
    rows, worst = regression(nets)
    print("\n§3 table problems:", problems or "none")
    for r in rows:
        print(r)
    print(f"worst regression error: {worst * 1e3:.3f} mV (tol {TOL * 1e3:.0f} mV)")
    (out / "step2_report.json").write_text(json.dumps(
        {"table_problems": problems, "regression": rows, "worst_err_V": worst}, indent=1))
    assert not problems and worst <= TOL


if __name__ == "__main__":
    main()
