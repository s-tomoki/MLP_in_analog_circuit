"""Phase 5 Step 4: X2 + noD1 + [-0.5, 5] V, common 100 patterns, models V1 / M02u / N43u / N43v.

Classification from d = V(L1_P1) - V(L1_P0) (no comparator): 1 if d > 0, 0 if d < 0,
'unstable' if |d| < 10 mV. Pass/fail on classification = mismatches vs the Python reference of the
same circuit (X2, [-0.5, 5] V), excluding unstable patterns and Python ties (user decision).
A log with "Simulation Failed" counts as NOT converged even if it has "Total elapsed time".
"""

import csv
import itertools
import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import p5_common as p5  # noqa: E402,I001  (sets sys.path)
import p2_load  # noqa: E402
import p3_common as pc  # noqa: E402

KEYS = ("h0", "h1", "o0", "o1")
STAGES = ("add-sum", "ideal-diode", "follower")
VPOS, VNEG = p5.VPOS, p5.VNEG
FIG = p5.OUT / "figures"
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK2, GRID, SURFACE = "#52514e", "#dddcd6", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})
# datasheet limits relative to the op amp's own supply (V-, V+)
LIMITS = {
    "MCP6002": {"in_absmax": (-1.0, 1.0), "vicm": (-0.3, 0.3), "vid_absmax": None,
                "pin_absmax_A": 30e-3},
    "NJU7043": {"in_absmax": (0.0, 0.0), "vicm": (0.0, 0.0), "vid_absmax": 7.0,
                "pin_absmax_A": None},
}
IC_OF = {"M02u": "MCP6002", "N43u": "NJU7043", "N43v": "NJU7043", "V1": None}
_ORIG_OK = p2_load.chunk_ok


def chunk_ok(run_dir, name):
    log = run_dir / f"{name}.log"
    if not log.exists():
        return False
    t = log.read_text(errors="ignore")
    return "Total elapsed time" in t and "Simulation Failed" not in t


p2_load.chunk_ok = chunk_ok


def classify(d):
    return np.where(np.abs(d) < p5.UNSTABLE_MV * 1e-3, -2, np.where(d > 0, 1, 0))


def run_complete(run_dir):
    if not (run_dir / "wall.txt").exists():
        return False
    m = json.loads((run_dir / "manifest.json").read_text())
    return all(chunk_ok(run_dir, c["name"]) for c in m["chunks"])


def load(cfg, vos, runs_dir=None, run=None):
    runs_dir = runs_dir or p5.RUNS5
    if run is None:
        run = f"{cfg}_{vos}"
        if not run_complete(runs_dir / run):
            run = f"{cfg}sub_{vos}"
    p2_load.RUNS = runs_dir
    n = 4153
    data, st, oa, info, man = p2_load.load_run(run, n, allow_missing=True)
    ids_all, groups = p5.core_patterns()
    sel = np.array([i for i in ids_all if not np.isnan(data["v(l1_p0_rnd)"][i])], dtype=int)
    return {"cfg": cfg, "vos": vos, "run": run, "runs_dir": runs_dir, "data": data, "st": st,
            "oa": oa, "ids": sel, "groups": groups, "n_attempt": 100,
            "src": "step" if "sub_" not in run else "per-pattern"}


def V(r, net):
    return r["data"][f"v({net.lower()})"][r["ids"]]


def analyse(r, ref, ops):
    ids, st, oa = r["ids"], r["st"], r["oa"]
    cfg = r["cfg"]
    oc = ops.get(cfg, {})
    ic = IC_OF.get(cfg)
    out = {}
    per = {}
    for k, s in st.items():
        per[k] = {"pre": V(r, s["addsum_out"]), "post": V(r, s["follower_out"]),
                  "dop": V(r, s["diode_opout"]), "dout": V(r, s["follower_inp"])}
    r["per"] = per
    d = per["o1"]["post"] - per["o0"]["post"]
    r["d"] = d
    c_lt, c_py = classify(d), classify(ref["margin"][ids])
    tie_py = ref["pred"][ids] == -1
    stable = (c_lt != -2) & (c_py != -2) & ~tie_py
    r["cls"] = c_lt
    g = np.array([r["groups"][int(i)] for i in ids])
    out["converged"] = {grp: int(np.sum(g == grp)) for grp in ("top", "rand")}
    out["mismatch_vs_py"] = {grp: int(np.sum((c_lt != c_py) & stable & (g == grp)))
                             for grp in ("top", "rand")}
    out["unstable"] = {grp: int(np.sum((c_lt == -2) & (g == grp))) for grp in ("top", "rand")}
    c4 = np.load(pc.P1 / "case_results.npz")["4__pred"][ids]
    ok4 = (c_lt == c4) & (c4 != -1)
    out["agree_case4"] = {grp: f"{int(np.sum(ok4 & (g == grp)))}/{int(np.sum(g == grp))}"
                          for grp in ("top", "rand")}
    w = np.load(pc.P1 / "patterns.npz")["counts"][ids]
    out["agree_case4_weighted"] = float(np.sum(w * ok4) / w.sum()) if len(w) else float("nan")
    out["min_abs_d_V"] = float(np.abs(d).min()) if len(d) else float("nan")
    # errors vs Python
    out["post_err_max_mV"] = {k: float(np.abs(per[k]["post"] - ref[f"{k}_post"][ids]).max() * 1e3)
                              for k in KEYS}
    neg = {k: ref[f"{k}_pre"][ids] < 0 for k in KEYS}
    out["relu0_float_mV"] = [float(min(per[k]["post"][neg[k]].min() for k in KEYS if neg[k].any()) * 1e3),
                             float(max(per[k]["post"][neg[k]].max() for k in KEYS if neg[k].any()) * 1e3)]
    # upper headroom (super-diode at op-amp output)
    tops = {"add-sum": max(per[k]["pre"].max() for k in KEYS),
            "ideal-diode": max(per[k]["dop"].max() for k in KEYS),
            "follower": max(per[k]["post"].max() for k in KEYS)}
    out["headroom_V"] = {s: float(VPOS - v) for s, v in tops.items()}
    out["headroom_min_V"] = min(out["headroom_V"].values())
    # stress: input pins and VID for every op amp
    stress = []
    insts = {s: [st[k][key] for k in KEYS] for s, key in
             (("add-sum", "addsum"), ("ideal-diode", "diode"), ("follower", "follower"))}
    lim = LIMITS.get(ic)
    for stg, lst in insts.items():
        for inst in lst:
            vp_, vn_ = V(r, oa[inst]["inp"]), V(r, oa[inst]["inn"])
            vid = vp_ - vn_
            row = {"config": cfg, "vos": r["vos"], "stage": stg, "inst": inst,
                   "in_min_V": float(min(vp_.min(), vn_.min())),
                   "in_max_V": float(max(vp_.max(), vn_.max())),
                   "vid_max_abs_V": float(np.abs(vid).max()),
                   "vid_at_max_signed_V": float(vid[np.argmax(np.abs(vid))])}
            if lim:
                lo, hi = VNEG + lim["in_absmax"][0], VPOS + lim["in_absmax"][1]
                row["in_absmax_range"] = f"{lo:g}..{hi:g}"
                row["in_absmax_margin_V"] = float(min(row["in_min_V"] - lo, hi - row["in_max_V"]))
                row["in_absmax_viol_patterns"] = int(np.sum((np.minimum(vp_, vn_) < lo)
                                                            | (np.maximum(vp_, vn_) > hi)))
                clo, chi = VNEG + lim["vicm"][0], VPOS + lim["vicm"][1]
                row["vicm_viol_patterns(in+)"] = int(np.sum((vp_ < clo) | (vp_ > chi)))
                row["vid_absmax_V"] = lim["vid_absmax"] if lim["vid_absmax"] else "none"
                row["vid_viol_patterns"] = (int(np.sum(np.abs(vid) > lim["vid_absmax"]))
                                            if lim["vid_absmax"] else 0)
            stress.append(row)
    out["stress"] = stress
    # output currents per stage
    iout = {}
    for stg, lst in insts.items():
        iout[stg] = max(float(np.abs(-r["data"][f"ix(xoa_{i.lower()}:out)"][ids]).max()) for i in lst)
    out["iout_max_A"] = iout
    ilim = oc.get("ilimit")
    out["ilimit_hits"] = ({stg: int(sum(np.sum(np.abs(r["data"][f"ix(xoa_{i.lower()}:out)"][ids])
                                               >= 0.98 * ilim) for i in lst))
                           for stg, lst in insts.items()} if ilim else "n/a (vendor model)")
    # supply currents (12 op amps on V+/V-; no comparator)
    iq_add = 0.0 if oc.get("Iq_in_model", True) or oc.get("kind") == "v" else oc.get("ds_iq_typ", 0.0)
    ip, im, ic_ = -r["data"]["i(v+)"][ids], r["data"]["i(v-)"][ids], -r["data"]["i(vcc)"][ids]
    out["supply"] = {"I(V+)": [float(ip.mean() + 12 * iq_add), float(ip.max() + 12 * iq_add)],
                     "I(V-)": [float(im.mean() + 12 * iq_add), float(im.max() + 12 * iq_add)],
                     "I(VCC)": [float(ic_.mean()), float(ic_.max())],
                     "iq_added_per_ch_A": iq_add}
    # per-pin V- current and worst pair (dual package)
    allinst = [i for lst in insts.values() for i in lst]
    pin = {i: -r["data"][f"ix(xoa_{i.lower()}:vn)"][ids] + iq_add for i in allinst}
    best = max(itertools.combinations(allinst, 2), key=lambda ab: float((pin[ab[0]] + pin[ab[1]]).max()))
    out["pin_max_A"] = float(max(v.max() for v in pin.values()))
    out["worst_pair"] = [list(best), float((pin[best[0]] + pin[best[1]]).max())]
    # saturation / D2 reverse bias
    rail = oc.get("rail", 0.0) if oc.get("kind") == "u" else 0.042
    sat_n, sat_v, rv, ri = 0, [], 0.0, 0.0
    for k, s in st.items():
        dop, dout = per[k]["dop"], per[k]["dout"]
        sat = dop <= VNEG + rail + 0.02
        sat_n += int(sat.sum())
        if sat.any():
            sat_v += [float(dop[sat].min()), float(dop[sat].max())]
        x = dout - dop
        i = int(np.argmax(x))
        if x[i] > rv:
            rv, ri = float(x[i]), float(abs(r["data"][f"i(d2_{s['diode'].lower()})"][ids][i]))
    out["sat"] = {"pattern_neurons": sat_n, "opout_V": [min(sat_v), max(sat_v)] if sat_v else None,
                  "d2_reverse_V": rv, "d2_reverse_I_A": ri}
    out["l1"] = {"L1_P0": [float(per["o0"]["post"].min()), float(per["o0"]["post"].max())],
                 "L1_P1": [float(per["o1"]["post"].min()), float(per["o1"]["post"].max())],
                 "d_pct": [float(x) for x in np.percentile(d, [0, 1, 5, 50, 95, 99, 100])]}
    return out


def vid_crosscheck(r, ref):
    """add-sum saturated at the lower rail: LTspice V(in-)-V(in+) vs beta*(V_meas - V_ideal)."""
    beta = {}
    with open(p5.PROJECT / "results" / "phase4_vid" / "beta_table.csv") as f:
        for row in csv.DictReader(f):
            if row["cond"] == p5.COND:
                beta[row["neuron"]] = float(row["beta"])
    rows = []
    for k, s in r["st"].items():
        pre = r["per"][k]["pre"]
        vid = V(r, r["oa"][s["addsum"]]["inn"]) - V(r, r["oa"][s["addsum"]]["inp"])
        vi = ref[f"{k}_pre_raw"][r["ids"]]
        sat = vi < VNEG
        if sat.any():
            pred = beta[k] * (pre[sat] - vi[sat])
            rows.append({"config": r["cfg"], "vos": r["vos"], "neuron": k, "beta": beta[k],
                         "n_saturated": int(sat.sum()),
                         "vid_ltspice_max_V": float(vid[sat].max()),
                         "vid_formula_max_V": float(pred.max()),
                         "max_abs_diff_mV": float(np.abs(vid[sat] - pred).max() * 1e3)})
    return rows


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    ops = p5.OPAMPS
    ref = np.load(p5.OUT / "python_ref_X2_vm0p5.npz")
    R = {}
    for cfg, vos in [("V1", "vos0")] + [(c, v) for c in ("M02u", "N43u", "N43v") for v in ("vosp", "vosn")]:
        try:
            R[(cfg, vos)] = load(cfg, vos)
        except FileNotFoundError:
            continue
    A = {k: analyse(r, ref, ops) for k, r in R.items()}
    # phase 4 MCP6002 X2 (-1 V) for the reference comparison
    R4 = {}
    for vos, run in (("vosp", "MCP6002_X2_vosp"), ("vosn", "MCP6002sub_X2_vosn")):
        R4[vos] = load("M02u(P4,-1V)", vos, p5.PROJECT / "work" / "p4_runs", run)

    # ---- outputs
    stress_rows, sup_rows, l1_rows, vid_rows = [], [], [], []
    for k, a in A.items():
        r = R[k]
        stress_rows += a["stress"]
        vid_rows += vid_crosscheck(r, ref)
        sp = a["supply"]
        for q in ("I(V+)", "I(V-)", "I(VCC)"):
            sup_rows.append({"config": k[0], "vos": k[1], "quantity": q, "mean_A": sp[q][0],
                             "max_A": sp[q][1], "iq_added_per_ch_A": sp["iq_added_per_ch_A"]})
        sup_rows.append({"config": k[0], "vos": k[1], "quantity": "worst pin pair " + "+".join(a["worst_pair"][0]),
                         "mean_A": "", "max_A": a["worst_pair"][1], "iq_added_per_ch_A": sp["iq_added_per_ch_A"]})
        for nm, rng in (("L1_P0", a["l1"]["L1_P0"]), ("L1_P1", a["l1"]["L1_P1"])):
            l1_rows.append({"config": k[0], "vos": k[1], "node": nm, "min_V": rng[0], "max_V": rng[1]})
        l1_rows.append({"config": k[0], "vos": k[1], "node": "d pct 0/1/5/50/95/99/100",
                        "min_V": " ".join(f"{x:.4f}" for x in a["l1"]["d_pct"]), "max_V": ""})
        write_per_pattern(r, a)
    for name, rows in (("stress_check.csv", stress_rows), ("supply_current_phase5.csv", sup_rows),
                       ("l1_range.csv", l1_rows), ("vid_crosscheck.csv", vid_rows)):
        if rows:
            keys = list(dict.fromkeys(k for row in rows for k in row))
            with open(p5.OUT / name, "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=keys)
                wr.writeheader()
                wr.writerows(rows)
    figures(R, A, ref)
    write_summary(R, A, R4, ref, ops, vid_rows)
    for d in sorted(p for p in p5.RUNS5.iterdir() if p.is_dir()):
        nd = p5.OUT / "netlists" / d.name
        nd.mkdir(parents=True, exist_ok=True)
        for f in [*d.glob("*.cir"), *d.glob("*.log"), *d.glob("*.json"), *d.glob("*.lib"),
                  *d.glob("timing.csv"), *d.glob("wall.txt"), *d.glob("run.out")]:
            shutil.copy2(f, nd / f.name)
    print((p5.OUT / "summary_phase5.md").read_text())


def write_per_pattern(r, a):
    vnames = sorted(k for k in r["data"] if k.startswith("v("))
    with open(p5.OUT / f"per_pattern_{r['cfg']}_{r['vos']}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["pattern_id", "group", "class(-2=unstable)", "d_V"] + vnames
                    + ["i(v+)", "i(v-)", "i(vcc)"])
        for j, i in enumerate(r["ids"]):
            wr.writerow([i, r["groups"][int(i)], int(r["cls"][j]), f"{r['d'][j]:.6g}"]
                        + [f"{r['data'][k][i]:.6g}" for k in vnames]
                        + [f"{r['data'][k][i]:.6g}" for k in ("i(v+)", "i(v-)", "i(vcc)")])


def figures(R, A, ref):
    cols = {"V1": INK2, "M02u": C1, "N43u": C3, "N43v": C2}
    # L1_P0 vs L1_P1 scatter
    fig, ax = plt.subplots(figsize=(6, 5))
    ids = np.array(p5.core_patterns()[0])
    ax.scatter(ref["o0_post"][ids], ref["o1_post"][ids], s=26, facecolors="none", edgecolors=INK2,
               label="Python", linewidths=0.8)
    for (cfg, vos), r in R.items():
        if vos in ("vos0", "vosp"):
            ax.scatter(r["per"]["o0"]["post"], r["per"]["o1"]["post"], s=8, color=cols[cfg],
                       label=f"{cfg} {vos}", linewidths=0)
    lim = max(3.2, ax.get_xlim()[1])
    ax.plot([0, lim], [0, lim], color=GRID, linewidth=0.8)
    ax.set_xlabel("V(L1_P0) [V]")
    ax.set_ylabel("V(L1_P1) [V]")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Output layer (common 100 patterns); class 1 above the diagonal", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "l1_scatter.png", dpi=130)
    plt.close(fig)
    # d histogram
    fig, axs = plt.subplots(1, len(R), figsize=(3.2 * len(R), 2.8), squeeze=False)
    for ax, ((cfg, vos), r) in zip(axs[0], R.items()):
        ax.hist(r["d"], bins=np.linspace(-4, 4, 81), color=cols[cfg], edgecolor=SURFACE, linewidth=0.4)
        ax.axvspan(-0.01, 0.01, color=GRID)
        ax.set_title(f"{cfg} {vos} (n={len(r['d'])})", fontsize=8)
        ax.set_xlabel("d = V(L1_P1) − V(L1_P0) [V]", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "d_hist.png", dpi=120)
    plt.close(fig)
    # VID per stage
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, stg in zip(axs, STAGES):
        for (cfg, vos), a in A.items():
            vals = [row["vid_max_abs_V"] for row in a["stress"] if row["stage"] == stg]
            ax.scatter([f"{cfg}\n{vos}"] * len(vals), vals, s=14, color=cols[cfg])
        ax.set_title(f"{stg}: max |V(in+) − V(in−)| per op amp", fontsize=9)
        ax.set_ylabel("[V]")
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "vid_by_stage.png", dpi=120)
    plt.close(fig)


def md(h, rows):
    s = "| " + " | ".join(h) + " |\n|" + "---|" * len(h) + "\n"
    return s + "".join("| " + " | ".join(str(c) for c in row) + " |\n" for row in rows)


def write_summary(R, A, R4, ref, ops, vid_rows):
    pf = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    s = "# Phase 5 結果サマリー:最終候補(MCP6002 が主役、NJU7043 は比較)\n\n"
    s += ("- 回路:X2(500 kΩ 以上を開放)、全抵抗を10倍、ideal-diode の D1 を削除、電源 +5 / −0.5 V。"
          "コンパレータは削除し、d = V(L1_P1) − V(L1_P0) の符号で判定した(|d| < 10 mV は判定不安定)。\n"
          "- パターン:共通 100 パターン(上位 50 / 無作為 50)。集計はパターン単位で、上位 50 は"
          "判定境界付近とケース4 のタイを集めた、偏った標本である。\n"
          "- 分類の合否:同じ回路の Python 理想計算(X2、[−0.5, 5] V)との不一致の件数で判定する。"
          "判定不安定のパターンと、Python でタイのパターンは除く。ケース4 との一致率は併記する。\n"
          "- モデル:M02u = MCP6002 の UniversalOpAmp2(承認済み)。N43u = NJU7043 の UniversalOpAmp2。"
          "N43v = NJU7043 のメーカーモデル。**MCP6002 のメーカーモデルは LTspice で収束せず、"
          "見送った**(`model_check.md`)。\n"
          "- Vos は、フォロワの出力がずれる向きで ±max にそろえた(N43v は VOS の符号を反転して渡した)。\n\n")
    s += "## 判定表\n\n"
    rows = []
    for (cfg, vos), a in A.items():
        ic = IC_OF.get(cfg)
        st = [x for x in a["stress"]]
        abs_ok = all(x.get("in_absmax_viol_patterns", 0) == 0 for x in st)
        vid_ok = all(x.get("vid_viol_patterns", 0) == 0 for x in st)
        mm = sum(a["mismatch_vs_py"].values())
        rows.append((f"{cfg} {vos}", R[(cfg, vos)]["src"],
                     f"{a['converged']['top']}/50, {a['converged']['rand']}/50",
                     f"{a['mismatch_vs_py']['top']} / {a['mismatch_vs_py']['rand']} {pf(mm == 0)}",
                     f"{a['unstable']['top']} / {a['unstable']['rand']}",
                     f"{a['agree_case4']['top']}, {a['agree_case4']['rand']}(参考:{a['agree_case4_weighted']:.1%})",
                     f"{a['min_abs_d_V'] * 1e3:.1f} mV {pf(a['min_abs_d_V'] >= 0.3)}",
                     f"{a['headroom_min_V']:.2f} V {pf(a['headroom_min_V'] >= 0.3)}",
                     "—" if ic is None else pf(abs_ok), "—" if ic is None else pf(vid_ok)))
    s += md(["構成", "実行", "収束(上位, 無作為)", "Python との不一致(上位 / 無作為)",
             "判定不安定(上位 / 無作為)", "ケース4 との一致(上位, 無作為)", "最小 |d|",
             "上側レール余裕(最小)", "入力端子の絶対最大定格", "差動入力電圧"], rows)

    s += "\n## Python 理想計算との比較\n\n"
    rows = [(f"{c} {v}", " / ".join(f"{a['post_err_max_mV'][k]:.1f}" for k in KEYS),
             f"{a['relu0_float_mV'][0]:+.1f} 〜 {a['relu0_float_mV'][1]:+.1f}")
            for (c, v), a in A.items()]
    s += md(["構成", "ReLU 後の最大誤差 h0/h1/o0/o1 [mV]", "ReLU の「0」の浮き [mV]"], rows)

    s += "\n## モデル間の比較(N43v と N43u、同じパターン・同じ Vos)\n\n"
    rows = []
    for vos in ("vosp", "vosn"):
        a, b = R.get(("N43v", vos)), R.get(("N43u", vos))
        if a is None or b is None:
            continue
        c, ia, ib = np.intersect1d(a["ids"], b["ids"], return_indices=True)
        dcls = int(np.sum(a["cls"][ia] != b["cls"][ib]))
        dpost = {k: float(np.abs(a["per"][k]["post"][ia] - b["per"][k]["post"][ib]).max() * 1e3) for k in KEYS}
        ddop = float(max(np.abs(a["per"][k]["dop"][ia] - b["per"][k]["dop"][ib]).max() for k in KEYS) * 1e3)
        dhead = {s_: A[("N43v", vos)]["headroom_V"][s_] - A[("N43u", vos)]["headroom_V"][s_] for s_ in STAGES}
        rows.append((vos, len(c), dcls, " / ".join(f"{dpost[k]:.1f}" for k in KEYS), f"{ddop:.0f}",
                     " / ".join(f"{dhead[s_]:+.3f}" for s_ in STAGES)))
    s += md(["Vos", "比較したパターン", "分類の差", "ReLU 後の差の最大 h0/h1/o0/o1 [mV]",
             "スーパーダイオードのオペアンプ出力の差の最大 [mV]", "上側レール余裕の差(v − u)add-sum / diode / follower [V]"], rows)

    s += "\n## 参考:電源 V− を −1 V から −0.5 V にした影響(MCP6002、Phase 4 の X2 と M02u)\n\n"
    rows = []
    for vos in ("vosp", "vosn"):
        a, b = R4.get(vos), R.get(("M02u", vos))
        if a is None or b is None:
            continue
        c, ia, ib = np.intersect1d(a["ids"], b["ids"], return_indices=True)
        pa = {k: a["data"][f"v({a['st'][k]['follower_out'].lower()})"][a["ids"]][ia] for k in KEYS}
        pb = {k: b["per"][k]["post"][ib] for k in KEYS}
        dmax = max(float(np.abs(pa[k] - pb[k]).max()) for k in KEYS) * 1e3
        da = pa["o1"] - pa["o0"]
        ch = int(np.sum(classify(da) != b["cls"][ib]))
        dopa = min(float(a["data"][f"v({a['st'][k]['diode_opout'].lower()})"][a["ids"]].min()) for k in KEYS)
        rows.append((vos, len(c), ch, f"{dmax:.2f}", f"{a['data']['i(v-)'][a['ids']].max() * 1e3 + 12 * 0.1:.2f} → "
                     f"{A[('M02u', vos)]['supply']['I(V-)'][1] * 1e3:.2f}",
                     f"{dopa:.3f} → {A[('M02u', vos)]['sat']['opout_V'][0] if A[('M02u', vos)]['sat']['opout_V'] else float('nan'):.3f}"))
    s += md(["Vos", "比較したパターン", "分類の差", "ReLU 後の差の最大 [mV]",
             "V− 電流の最大 [mA](Iq typ 込み)−1 V → −0.5 V", "飽和時のスーパーダイオードのオペアンプ出力 [V]"], rows)

    s += "\n## 報告項目\n\n### 入力端子、差動入力電圧、入力同相範囲(段ごとの最悪値)\n\n"
    rows = []
    for (cfg, vos), a in A.items():
        for stg in STAGES:
            xs = [x for x in a["stress"] if x["stage"] == stg]
            rows.append((f"{cfg} {vos}", stg, f"{min(x['in_min_V'] for x in xs):.3f} 〜 {max(x['in_max_V'] for x in xs):.3f}",
                         xs[0].get("in_absmax_range", "—"),
                         "—" if "in_absmax_margin_V" not in xs[0] else f"{min(x['in_absmax_margin_V'] for x in xs):.3f}",
                         f"{max(x['vid_max_abs_V'] for x in xs):.3f}",
                         "—" if "vicm_viol_patterns(in+)" not in xs[0] else sum(x["vicm_viol_patterns(in+)"] for x in xs)))
    s += md(["構成", "段", "入力電圧の範囲 [V]", "入力端子の絶対最大定格 [V]", "定格までの最小余裕 [V]",
             "最大 |VID| [V]", "入力同相範囲の違反(パターン、in+)"], rows)
    if vid_rows:
        s += "\n**VID の照合**(add-sum が下側で飽和したとき):LTspice の V(in−) − V(in+) と、" \
             "式 β·(V_out − V_ideal)(`results/phase4_vid/beta_table.csv` の β)の最大差は " \
             f"{max(r_['max_abs_diff_mV'] for r_ in vid_rows):.1f} mV。詳細は `vid_crosscheck.csv`。\n"

    s += "\n### 出力電流、電源電流、IC あたりの電源端子の電流、飽和と D2 の逆バイアス\n\n"
    rows = []
    for (cfg, vos), a in A.items():
        sp = a["supply"]
        ic = IC_OF.get(cfg)
        pin_lim = LIMITS.get(ic, {}).get("pin_absmax_A") if ic else None
        pair = f"{a['worst_pair'][1] * 1e3:.2f} mA({'+'.join(a['worst_pair'][0])})"
        if pin_lim:
            pair += f" / 定格 ±{pin_lim * 1e3:.0f} mA {pf(a['worst_pair'][1] <= pin_lim)}"
        sat = a["sat"]
        rows.append((f"{cfg} {vos}", " / ".join(f"{a['iout_max_A'][s_] * 1e3:.2f}" for s_ in STAGES),
                     a["ilimit_hits"] if isinstance(a["ilimit_hits"], str) else sum(a["ilimit_hits"].values()),
                     f"{sp['I(V+)'][0] * 1e3:.2f} / {sp['I(V+)'][1] * 1e3:.2f}",
                     f"{sp['I(V-)'][0] * 1e3:.2f} / {sp['I(V-)'][1] * 1e3:.2f}",
                     f"{sp['I(VCC)'][0] * 1e3:.2f} / {sp['I(VCC)'][1] * 1e3:.2f}", pair,
                     "—" if sat["opout_V"] is None else f"{sat['pattern_neurons']}({sat['opout_V'][0]:.3f} V)",
                     f"{sat['d2_reverse_V']:.2f} V / {sat['d2_reverse_I_A'] * 1e9:.2f} nA"))
    s += md(["構成", "出力電流の最大 add-sum / diode / follower [mA]", "ilimit 到達",
             "I(V+) 平均 / 最大 [mA]", "I(V−) 平均 / 最大 [mA]", "I(VCC) 平均 / 最大 [mA]",
             "同じ IC の最悪の 2 ch の V− ピン電流の和", "飽和(パターン×ニューロン、出力電圧)",
             "D2 の逆バイアス / 逆方向電流"], rows)
    s += ("\nIq の扱い:M02u と N43u は、モデルが Iq を含まないので、12 ch × Iq(typ)を I(V+)、I(V−)、"
          "ピン電流に加算した。N43v はモデルが Iq を含むので、加算していない。"
          "電源は、Analog Discovery 3 の +5 V / −0.5 V から供給する前提。"
          "VCC(3.3 V)は、バイアス抵抗の電流だけ(画素入力は含まない)。\n")

    s += "\n### 出力層の電圧(後段の設計材料)\n\n"
    rows = [(f"{c} {v}", f"{a['l1']['L1_P0'][0]:.3f} 〜 {a['l1']['L1_P0'][1]:.3f}",
             f"{a['l1']['L1_P1'][0]:.3f} 〜 {a['l1']['L1_P1'][1]:.3f}",
             " / ".join(f"{x:+.3f}" for x in a["l1"]["d_pct"])) for (c, v), a in A.items()]
    s += md(["構成", "L1_P0 [V]", "L1_P1 [V]", "d のパーセンタイル 0/1/5/50/95/99/100 [V]"], rows)
    s += "\n図:`figures/l1_scatter.png`、`figures/d_hist.png`、`figures/vid_by_stage.png`。\n"

    f = p5.P5 / "config" / "phase5_findings.md"
    s += "\n## 所見と採用判断\n\n" + (f.read_text(encoding="utf-8") if f.exists() else "(未記入)\n")
    (p5.OUT / "summary_phase5.md").write_text(s, encoding="utf-8")


if __name__ == "__main__":
    main()
