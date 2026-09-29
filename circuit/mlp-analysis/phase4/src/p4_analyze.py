"""Phase 4 Step C: D1-removed ideal-diode, common 100 patterns, compared with Phase 3.

Reuses (imported, unchanged): src/p2_analyze.analyse_run, phase3/src/p3_analyze.{analyse,
ref_arrays, run_state}. Statistics are primarily per PATTERN and per group (top 50 / random 50);
count-weighted values are given for reference only (the 100 patterns are not a representative
sample: pattern 206 alone accounts for 962 samples).
"""

import csv
import itertools
import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import p4_common as p4c  # noqa: E402,I001  (sets sys.path)
import p3_common as pc  # noqa: E402
import p3_analyze as p3a  # noqa: E402
import p2_analyze as p2a  # noqa: E402

KEYS = p2a.KEYS
STAGES = p2a.STAGES
ICS = ("NJU7032", "NJU7062", "MCP6002")
VOS = ("vosp", "vosn")
VPOS, VNEG = 5.0, -1.0
FIG = p4c.OUT / "figures"
C1, C2 = "#2a78d6", "#eb6834"
INK2, SURFACE = p2a.INK2, p2a.SURFACE
AGREE_MIN = p2a.AGREE_MIN
MCP_PIN_ABSMAX = 30e-3


# ------------------------------------------------------------------ loading
def p4_source(ic, cond, vos):
    if ic == "V1":
        return f"V1_{cond}_vos0_noD1", "step"
    run = f"{ic}_{cond}_{vos}"
    if p3a.run_state(p4c.RUNS4 / run) == "full":
        return run, "step"
    sub = f"{ic}sub_{cond}_{vos}"
    if p3a.run_state(p4c.RUNS4 / sub):
        return sub, "per-pattern"
    return None, None


def p3_source(ic, cond, vos):
    if ic == "V1":
        return f"V1_{cond}_vos0"
    for run in (f"{ic}sub_{cond}stepfill_{vos}", f"{ic}_{cond}_{vos}", f"{ic}sub_{cond}_{vos}"):
        st = p3a.run_state(p4c.RUNS3 / run)
        if st == "full" or (st and "sub_" in run):
            return run
    return None


def load(run, runs_dir, ops, pats, ref, core):
    """Phase 4 runs have no D1: supply zero D1 currents so analyse_run's clamp sum is 0."""
    orig = p3a.p2_load.load_run
    if runs_dir == p4c.RUNS4:
        diodes = [n["diode"].lower() for n in
                  json.loads((runs_dir / run / "circuit_info.json").read_text())["neurons"]]

        def with_zero_d1(*a, **k):
            data, *rest = orig(*a, **k)
            for dname in diodes:
                data.setdefault(f"i(d1_{dname})", np.where(np.isnan(data["v(class)"]), np.nan, 0.0))
            return (data, *rest)
        p3a.p2_load.load_run = with_zero_d1
    try:
        r = p3a.analyse(run, runs_dir, ops, pats, ref, restrict=core)
    finally:
        p3a.p2_load.load_run = orig
    r["ids"] = r["sel"]
    return r


# ------------------------------------------------------------------ per-config extras
def extras(r, oc):
    d, st = r["data"], None
    p3a.p2_load.RUNS = r["runs_dir"]
    st, oa, info = p3a.p2_load.stages(r["runs_dir"] / r["run"])
    out = {}
    # per-pin V- current (current flowing out of the op amp's V- pin into the supply = -Ix)
    insts = [s[k] for s in st.values() for k in ("addsum", "diode", "follower")]
    pin = {i: -d[f"ix(xoa_{i.lower()}:vn)"] + oc["ds_iq_typ"] for i in insts}
    out["pin_max_A"] = {i: float(v.max()) for i, v in pin.items()}
    best = max(itertools.combinations(insts, 2),
               key=lambda ab: float((pin[ab[0]] + pin[ab[1]]).max()))
    out["worst_pair"] = list(best)
    out["worst_pair_A"] = float((pin[best[0]] + pin[best[1]]).max())
    # super-diode saturation (op-amp output at V- side) and D2 reverse bias
    sat_n, sat_v, rev_v, rev_i = 0, [], 0.0, 0.0
    for k, s in st.items():
        dop = d[f"v({s['diode_opout'].lower()})"]
        dout = d[f"v({s['follower_inp'].lower()})"]
        sat = dop <= VNEG + oc["rail"] + p2a.NEAR_RAIL
        sat_n += int(sat.sum())
        if sat.any():
            sat_v += [float(dop[sat].min()), float(dop[sat].max())]
        rv = dout - dop
        i = int(np.argmax(rv))
        if rv[i] > rev_v:
            rev_v, rev_i = float(rv[i]), float(abs(d[f"i(d2_{s['diode'].lower()})"][i]))
    out["sat_pattern_neurons"] = sat_n
    out["sat_opout_V"] = [min(sat_v), max(sat_v)] if sat_v else None
    out["d2_rev_V"] = rev_v
    out["d2_rev_I_A"] = rev_i
    relu0 = [d[f"v({s['follower_out'].lower()})"][r["c1"][f"4__{k}_pre"] < 0]
             for k, s in st.items()]
    out["relu0_max_V"] = float(max((x.max() for x in relu0 if len(x)), default=0.0))
    return out


def vmax(r, idx, ops, k):
    """max I(V-) incl. 12 x Iq(typ) [mA] over the given patterns (nan if none)."""
    x = r["data"]["i(v-)"][idx]
    return float((x.max() + 12 * ops["configs"][k[0]]["ds_iq_typ"]) * 1e3) if len(x) else float("nan")


def by_group(r, groups, mask):
    """pattern counts per group for a boolean mask over r's patterns."""
    g = np.array([groups[int(p)] for p in r["ids"]])
    return {grp: (int(np.sum(mask & (g == grp))), int(np.sum(g == grp))) for grp in ("top", "rand")}


def agree_mask(r):
    return (r["pred"] == r["c1"]["4__pred"]) & (r["c1"]["4__pred"] != -1)


def common(a, b):
    return np.intersect1d(a["ids"], b["ids"], return_indices=True)


def write_per_pattern(r, name, groups):
    w, c1, ids = r["w"], r["c1"], r["ids"]
    vnames = sorted(k for k in r["data"] if k.startswith("v("))
    pins = sorted(k for k in r["data"] if k.startswith("ix(xoa_") and k.endswith(":vn)"))
    inames = sorted(r["iout_arr"])
    fl = sorted(r["flags"])
    with open(p4c.OUT / f"per_pattern_{name}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["pattern_id", "group", "count", "pred_case4", "pred_0s", "pred", "margin_V"]
                    + vnames + [f"iout({i})" for i in inames] + pins
                    + ["i_d1_sum", "i(v+)", "i(v-)", "i(vcc)"] + fl)
        for p in range(len(w)):
            wr.writerow([ids[p], groups[int(ids[p])], int(w[p]), c1["4__pred"][p],
                         c1["0s__pred"][p], r["pred"][p], f"{r['margin'][p]:.6g}"]
                        + [f"{r['data'][k][p]:.6g}" for k in vnames]
                        + [f"{r['iout_arr'][i][p]:.6g}" for i in inames]
                        + [f"{r['data'][k][p]:.6g}" for k in pins]
                        + [f"{r['d1'][p]:.6g}"]
                        + [f"{r['data'][k][p]:.6g}" for k in ("i(v+)", "i(v-)", "i(vcc)")]
                        + [int(r["flags"][k][p]) for k in fl])


# ------------------------------------------------------------------ main
def main():
    FIG.mkdir(parents=True, exist_ok=True)
    ops = json.loads((pc.PROJECT / "config" / "opamps.json").read_text())
    pats = np.load(pc.P1 / "patterns.npz")
    c1 = np.load(pc.P1 / "case_results.npz")
    py = np.load(pc.OUT / "python_ideal.npz")
    ids, groups = p4c.core_patterns()
    core = set(ids)

    R4, R3, src4 = {}, {}, {}
    for ic in ("V1",) + ICS:
        for cond in pc.CONDS:
            for vos in (("vos0",) if ic == "V1" else VOS):
                ref = p3a.ref_arrays(c1, py, cond)
                run4, how = p4_source(ic, cond, vos)
                if run4:
                    R4[(ic, cond, vos)] = load(run4, p4c.RUNS4, ops, pats, ref, core)
                    src4[(ic, cond, vos)] = how
                run3 = p3_source(ic, cond, vos)
                if run3:
                    R3[(ic, cond, vos)] = load(run3, p4c.RUNS3, ops, pats, ref, core)
    for k, r in R4.items():
        oc = ops["configs"][k[0]]
        r.update(extras(r, oc))
        write_per_pattern(r, f"{k[0]}_{k[1]}_{k[2]}", groups)
    for k, r in R3.items():
        oc = ops["configs"][k[0]]
        r.update(extras(r, oc))

    # ---- viewpoint 1: D1 removal (P4 vs P3, same patterns)
    diff_rows = []
    for k, r4 in R4.items():
        r3 = R3.get(k)
        if r3 is None:
            continue
        cmn, i4, i3 = common(r4, r3)
        ch = r4["pred"][i4] != r3["pred"][i3]
        post = max(float(np.abs(r4["per"][n]["post"][i4] - r3["per"][n]["post"][i3]).max())
                   for n in KEYS) if len(cmn) else float("nan")
        row = {"config": k[0], "cond": k[1], "vos": k[2], "src_p4": src4[k],
               "conv_p3": len(r3["ids"]), "conv_p4": len(r4["ids"]), "common": len(cmn),
               "pred_changed": int(ch.sum()),
               "post_max_abs_diff_mV": post * 1e3,
               "agree_case4_p3": f"{agree_mask(r3)[i3].mean():.4f}" if len(cmn) else "",
               "agree_case4_p4": f"{agree_mask(r4)[i4].mean():.4f}" if len(cmn) else "",
               "vminus_max_mA_p3": vmax(r3, i3, ops, k),
               "vminus_max_mA_p4": vmax(r4, i4, ops, k),
               "vminus_max_mA_p3_own": vmax(r3, slice(None), ops, k),
               "vminus_max_mA_p4_own": vmax(r4, slice(None), ops, k),
               "worst_pin_pair_mA_p3": r3["worst_pair_A"] * 1e3,
               "worst_pin_pair_mA_p4": r4["worst_pair_A"] * 1e3}
        for stg in STAGES[:3]:
            row[f"ilimit_{stg}_p3"] = int(r3["flags"][f"ilimit_{stg}"][i3].sum())
            row[f"ilimit_{stg}_p4"] = int(r4["flags"][f"ilimit_{stg}"][i4].sum())
        diff_rows.append(row)
    with open(p4c.OUT / "d1_removal_diff.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(diff_rows[0]))
        wr.writeheader()
        wr.writerows(diff_rows)

    # ---- supply currents
    sup_rows = []
    for k, r in R4.items():
        oc = ops["configs"][k[0]]
        for qn, nch, arr in (("I(V+)", 12, -r["data"]["i(v+)"]), ("I(V-)", 12, r["data"]["i(v-)"]),
                             ("I(VCC)", 1, -r["data"]["i(vcc)"])):
            sup_rows.append({"config": k[0], "cond": k[1], "vos": k[2], "quantity": qn,
                             "max_A_sim": float(arr.max()), "median_A_sim": float(np.median(arr)),
                             "iq_added_typ_A": nch * oc["ds_iq_typ"],
                             "max_A_total_typ": float(arr.max()) + nch * oc["ds_iq_typ"]})
        sup_rows.append({"config": k[0], "cond": k[1], "vos": k[2],
                         "quantity": f"worst pin pair {'+'.join(r['worst_pair'])}",
                         "max_A_sim": r["worst_pair_A"], "median_A_sim": "",
                         "iq_added_typ_A": 2 * oc["ds_iq_typ"],
                         "max_A_total_typ": r["worst_pair_A"]})
    with open(p4c.OUT / "supply_current_phase4.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(sup_rows[0]))
        wr.writeheader()
        wr.writerows(sup_rows)

    figures(R4, R3)
    write_summary(R4, R3, src4, diff_rows, groups, ops)
    # netlists / logs
    for d in sorted(p for p in p4c.RUNS4.iterdir() if p.is_dir()):
        nd = p4c.OUT / "netlists" / d.name
        nd.mkdir(parents=True, exist_ok=True)
        for f in [*d.glob("*.cir"), *d.glob("*.log"), *d.glob("*.json"), *d.glob("timing.csv"),
                  *d.glob("wall.txt"), *d.glob("run.out")]:
            shutil.copy2(f, nd / f.name)
    print((p4c.OUT / "summary_phase4.md").read_text())


def figures(R4, R3):
    # V- current: Phase 3 vs Phase 4 (max over patterns, per config)
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6), sharey=False)
    for ax, ic in zip(axs, ("V1",) + ICS):
        labs, v3, v4 = [], [], []
        for cond in pc.CONDS:
            for vos in (("vos0",) if ic == "V1" else VOS):
                k = (ic, cond, vos)
                if k in R4 and k in R3:
                    cmn, i4, i3 = common(R4[k], R3[k])
                    if not len(cmn):
                        continue
                    labs.append(f"{cond}{'' if ic == 'V1' else vos[-1]}")
                    v3.append(R3[k]["data"]["i(v-)"][i3].max() * 1e3)
                    v4.append(R4[k]["data"]["i(v-)"][i4].max() * 1e3)
        x = np.arange(len(labs))
        ax.bar(x - 0.2, v3, 0.4, color=C2, label="Phase 3 (with D1)")
        ax.bar(x + 0.2, v4, 0.4, color=C1, label="Phase 4 (D1 removed)")
        ax.set_xticks(x, labs, fontsize=7, rotation=45)
        ax.set_title(ic, fontsize=9)
        ax.set_ylabel("max I(V−) [mA] (model, no Iq)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", frameon=False)
    fig.suptitle("Negative supply current, same patterns (p = Vos+, n = Vos−)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.86, 0.93))
    fig.savefig(FIG / "vminus_current_p3_vs_p4.png", dpi=120)
    plt.close(fig)
    # ReLU error vs Python (X0, Vos+ / V1)
    fig, axs = plt.subplots(4, 4, figsize=(13, 11))
    for i, ic in enumerate(("V1",) + ICS):
        k = (ic, "X0", "vos0" if ic == "V1" else "vosp")
        r = R4.get(k)
        for j, n in enumerate(KEYS):
            ax = axs[i, j]
            if r is None:
                ax.axis("off")
                continue
            x, y = r["c1"][f"4__{n}_post"], r["per"][n]["post"]
            ax.scatter(x, (y - x) * 1e3, s=6, color=C1, linewidths=0)
            ax.axhline(0, color=INK2, linewidth=0.8)
            ax.set_title(f"{ic} {n}", fontsize=8)
            ax.set_xlabel("Python post [V]", fontsize=7)
            ax.set_ylabel("LTspice − Python [mV]", fontsize=7)
    fig.suptitle("ReLU output error vs Python ideal, X0, D1 removed (one dot per pattern)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / "relu_error_scatter_X0.png", dpi=110)
    plt.close(fig)


def pct(a, b):
    return f"{a}/{b}"


def write_summary(R4, R3, src4, diff_rows, groups, ops):
    pf = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    md = p2a.md_table
    s = "# Phase 4 結果サマリー:理想ダイオードの D1 を削除した版\n\n"
    s += ("- 回路:Phase 3 の回路(ケース4の全抵抗を10倍、X0〜X3 の開放)から、ideal-diode の D1"
          "(GND → オペアンプ出力)だけを削除した(D2 と R1 は残す)。ネットリストの差分は D1 の4行だけ"
          "であることを確認済み。\n"
          "- パターン:Phase 3 の共通 100 パターン(上位 50 = ケース4のマージンが小さい順 / 無作為 50)。"
          "**集計はパターン単位が基本。** 件数で重み付けした値は参考で、この 100 パターンは代表標本では"
          "ない(パターン 206 だけで 962 件を占める)。\n"
          "- 実行:まず `.op` + `.step`(100 パターンを1チャンク)で解き、打ち切られた構成は"
          "1パターンずつ `.op`(gmin=1e-10、20 秒)で解いた。LTspice は4並列まで。"
          "打ち切りは Windows 側の PID に `taskkill /F /T`。\n\n")

    # convergence + judgement
    s += "## 判定表と収束率(パターン単位)\n\n"
    rows = []
    for k, r in R4.items():
        ok_ag = agree_mask(r)
        bg = by_group(r, groups, ok_ag)
        pat_ag = ok_ag.mean() if len(ok_ag) else float("nan")
        cab = ("—" if r["comp_absmax"] is None else
               f"{r['comp_absmax']['max_in']:.2f}/{r['comp_absmax']['limit_hi']:.1f} V "
               f"{pf(r['ok']['comp_absmax'])}")
        conv = by_group(r, groups, np.ones(len(r["ids"]), bool))
        rows.append((f"{k[0]} {k[1]} {k[2]}", src4[k],
                     f"{conv['top'][1]}/50, {conv['rand'][1]}/50",
                     f"{pat_ag:.1%} {pf(pat_ag >= AGREE_MIN)}",
                     f"{bg['top'][0]}/{bg['top'][1]}, {bg['rand'][0]}/{bg['rand'][1]}",
                     f"{r['agree_case4']:.1%}",
                     f"{r['margin_min'] * 1e3:.1f} mV {pf(r['ok']['margin'])}",
                     f"{r['headroom_min']:.2f} V {pf(r['ok']['headroom'])}", cab))
    s += md(["構成", "実行", "収束(上位, 無作為)", "ケース4 との一致率(パターン)",
             "一致(上位, 無作為)", "参考:件数で重み付け", "最小マージン", "上側レール余裕",
             "コンパレータ入力 / 絶対最大定格"], rows)

    # viewpoint 1
    s += "\n## 観点1:D1 削除の影響(Phase 3 と同じパターンどうしの比較)\n\n"
    rows = []
    for d in diff_rows:
        rows.append((f"{d['config']} {d['cond']} {d['vos']}", f"{d['conv_p3']} → {d['conv_p4']}",
                     d["common"], d["pred_changed"] if d["common"] else "—",
                     f"{d['post_max_abs_diff_mV']:.1f}" if d["common"] else "—",
                     " / ".join(f"{d[f'ilimit_{st}_p3']}→{d[f'ilimit_{st}_p4']}"
                                for st in STAGES[:3]),
                     f"{d['vminus_max_mA_p3']:.1f} → {d['vminus_max_mA_p4']:.1f}"
                     f"(各自の収束分:{d['vminus_max_mA_p3_own']:.1f} → {d['vminus_max_mA_p4_own']:.1f})",
                     f"{d['worst_pin_pair_mA_p3']:.1f} → {d['worst_pin_pair_mA_p4']:.1f}"))
    s += md(["構成", "収束パターン数 P3 → P4", "比較したパターン", "予測の変化",
             "ReLU 後の最大差 [mV]", "ilimit 到達(パターン)add-sum / diode / follower",
             "V− 電流の最大 [mA](Iq 込み)", "最悪の2 ch の V− ピン電流の和 [mA]"], rows)

    # viewpoint 2
    s += "\n## 観点2:開放の影響(D1 削除版の X1〜X3 と X0 の比較)\n\n"
    rows = []
    for k, r in R4.items():
        if k[1] == "X0" or (k[0], "X0", k[2]) not in R4:
            continue
        x0 = R4[(k[0], "X0", k[2])]
        cmn, i, j = common(r, x0)
        ch = int(np.sum(r["pred"][i] != x0["pred"][j]))
        dm = float(np.abs(r["margin"][i] - x0["margin"][j]).max() * 1e3) if len(cmn) else 0
        rows.append((f"{k[0]} {k[2]}", k[1], len(cmn), ch, f"{dm:.0f}"))
    s += md(["構成", "条件", "比較したパターン", "X0 からの予測の変化", "最大 |Δマージン| [mV]"], rows)

    # viewpoint 3
    s += "\n## 観点3:IC の非理想性(同じ条件の Python 理想計算との比較)\n\n"
    rows = []
    for k, r in R4.items():
        ppy = np.load(pc.OUT / "python_ideal.npz")[f"{k[1]}__pred"][r["ids"]]
        diffp = int(np.sum(r["pred"] != ppy))
        e = {(x["neuron"], x["stage"]): x["max_abs_V"] for x in r["err_rows"]}
        rows.append((f"{k[0]} {k[1]} {k[2]}", len(r["ids"]), diffp,
                     " / ".join(f"{e[(n, 'post')] * 1e3:.0f}" for n in KEYS),
                     f"{r['relu0_max_V'] * 1e3:.2f}"))
    s += md(["構成", "パターン", "Python との予測の差", "ReLU 後の最大誤差 h0/h1/o0/o1 [mV]",
             "ReLU の「0」の最大浮き [mV]"], rows)

    # supply / saturation / D2
    s += "\n## 電源端子の電流、飽和、D2 の逆バイアス(Phase 4)\n\n"
    rows = []
    for k, r in R4.items():
        oc = ops["configs"][k[0]]
        lim = (f" / 定格 ±{MCP_PIN_ABSMAX * 1e3:.0f} mA {pf(r['worst_pair_A'] <= MCP_PIN_ABSMAX)}"
               if k[0] == "MCP6002" else "")
        rows.append((f"{k[0]} {k[1]} {k[2]}", f"{max(r['pin_max_A'].values()) * 1e3:.2f}",
                     f"{r['worst_pair_A'] * 1e3:.2f}({'+'.join(r['worst_pair'])}){lim}",
                     r["sat_pattern_neurons"],
                     "—" if r["sat_opout_V"] is None else
                     f"{r['sat_opout_V'][0]:.3f}〜{r['sat_opout_V'][1]:.3f}",
                     f"{r['d2_rev_V']:.2f} V / {r['d2_rev_I_A'] * 1e9:.2f} nA",
                     f"{(r['data']['i(v-)'].max() + 12 * oc['ds_iq_typ']) * 1e3:.2f}"))
    s += md(["構成", "1 ch の V− ピン電流の最大 [mA](Iq 込み)",
             "同じ IC の最悪の2 ch の和 [mA](組み合わせ)", "スーパーダイオードの飽和(パターン×ニューロン)",
             "飽和時のオペアンプ出力 [V]", "D2 の逆バイアスの最大 / そのときの逆方向電流",
             "V− 電流の最大 [mA](Iq 込み)"], rows)
    s += ("\n2 ch の組み合わせは、V+/V− 電源の 12 ch(add-sum、ideal-diode、follower が各4)"
          "から選ぶ全 66 通りのうち、サンプルごとの和の最大値が最も大きいもの。\n")

    f = p4c.P4 / "config" / "phase4_findings.md"
    s += "\n## 所見\n\n" + (f.read_text(encoding="utf-8") if f.exists() else "(未記入)\n")
    s += ("\n## 出力物\n\n- `per_pattern_<config>_<X*>_<vos>.csv`、`supply_current_phase4.csv`、"
          "`d1_removal_diff.csv`\n- `figures/vminus_current_p3_vs_p4.png`、"
          "`figures/relu_error_scatter_X0.png`\n- `netlists/`、`ideal-diode_noD1.asc`、"
          "実行スクリプト `phase4/src/`\n")
    (p4c.OUT / "summary_phase4.md").write_text(s, encoding="utf-8")


if __name__ == "__main__":
    main()
