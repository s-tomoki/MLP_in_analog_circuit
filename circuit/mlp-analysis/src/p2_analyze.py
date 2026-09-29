"""Phase 2 Steps 5-6: aggregate the LTspice runs, judge, plot, write summary_phase2.md."""

import csv
import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import p2_load  # noqa: E402
import paths  # noqa: E402

PROJECT = paths.PROJECT_ROOT
P1 = PROJECT / "results" / "phase1"
P2 = PROJECT / "results" / "phase2"
FIG = P2 / "figures"
KEYS = p2_load.KEYS
VPOS, VNEG, VCC = 5.0, -1.0, 3.3
MARGIN_MIN, HEADROOM_MIN, AGREE_MIN = 0.3, 0.3, 0.75
VOH_MIN, VOL_MAX = 2.0, 0.8
NEAR_RAIL = 20e-3
ILIM_FRAC = 0.98
STAGES = ("add-sum", "ideal-diode", "follower", "comparator")
RUN_ORDER = ["V1_vos0", "NJU7032_vosp", "NJU7032_vosn", "NJU7032sub_vosp", "NJU7032sub_vosn",
             "NJU7062_vosp", "NJU7062_vosn", "MCP6002_vosp", "MCP6002_vosn"]
SUBSET_RUNS = ("NJU7032sub_vosp", "NJU7032sub_vosn")  # one .op per pattern, partial coverage

C1, C2 = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#dddcd6", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})


def wavg(x, w):
    return float(np.sum(w * x) / np.sum(w))


def wpct(v, w, qs):
    o = np.argsort(v)
    cw = np.cumsum(w[o]) / w.sum()
    return [float(v[o][min(np.searchsorted(cw, q / 100.0), len(v) - 1)]) for q in qs]


def wstats(e, w):
    if len(e) == 0:
        return float("nan"), float("nan"), float("nan")
    m = np.average(e, weights=w)
    return float(m), float(np.sqrt(np.average((e - m) ** 2, weights=w))), float(np.abs(e).max())


def opamps_by_stage(st, oa):
    """stage -> list of (inst, supply) ; supply = (vss, vdd)."""
    out = {s: [] for s in STAGES}
    for key in KEYS:
        s = st[key]
        out["add-sum"].append(s["addsum"])
        out["ideal-diode"].append(s["diode"])
        out["follower"].append(s["follower"])
    out["comparator"].append("U1")
    return out


def analyse_run(run, ops, pats, c1_full):
    config = run.split("_")[0].replace("sub", "")
    oc = ops["configs"][config]
    w_full = pats["counts"].astype(float)
    data, st, oa, info, man = p2_load.load_run(run, len(w_full), allow_missing=True)
    # restrict everything to the simulated (converged) patterns
    sel = np.flatnonzero(~np.isnan(data["v(class)"]))
    data = {k: v[sel] for k, v in data.items()}
    c1 = {k: c1_full[k][sel] for k in c1_full.files}
    w = w_full[sel]
    n = len(sel)
    stages = opamps_by_stage(st, oa)
    V = lambda net: p2_load.v(data, net)  # noqa: E731
    r = {"run": run, "config": config, "vos": man["op"]["Vos"], "sel": sel, "c1": c1, "w": w,
         "options": man.get("options", []), "n_sim": len(man["chunks"]),
         "n_ok": n, "samples_ok": int(w.sum()), "groups": man.get("groups"),
         "c1_full_counts": pats["counts"]}

    # --- node voltages / errors vs case 4
    per = {}
    err_rows = []
    rail = oc["rail"]
    for key in KEYS:
        s = st[key]
        pre, post, dop = V(s["addsum_out"]), V(s["follower_out"]), V(s["diode_opout"])
        per[key] = {"pre": pre, "post": post, "diode_opout": dop}
        py_pre = c1[f"4__{key}_pre"]
        sat = (py_pre <= VNEG + NEAR_RAIL) | (pre <= VNEG + rail + NEAR_RAIL)
        per[key]["lower_sat"] = sat
        for stage, e, m in (("pre", pre - py_pre, ~sat),
                            ("post", post - c1[f"4__{key}_post"], np.ones(n, bool))):
            mean, sd, mx = wstats(e[m], w[m])
            err_rows.append({"run": run, "neuron": key, "name": s["name"], "stage": stage,
                             "n_samples": int(w[m].sum()), "mean_V": mean, "std_V": sd,
                             "max_abs_V": mx})

    # --- classification (digital CLASS)
    vclass = data["v(class)"]
    pred = np.where(vclass >= VOH_MIN, 1, np.where(vclass <= VOL_MAX, 0, -1))
    p4, p0s = c1["4__pred"], c1["0s__pred"]
    margin = per["o1"]["post"] - per["o0"]["post"]
    am = np.abs(margin)
    r["agree_case4"] = wavg((pred == p4) & (p4 != -1), w)
    r["agree_0s"] = wavg(pred == p0s, w)
    r["class_undefined"] = int(np.sum(w * (pred == -1)))
    r["class_undefined_patterns"] = int(np.sum(pred == -1))
    r["margin_min"] = float(am.min())
    r["margin_p"] = wpct(am, w, (1, 5, 50))
    r["margin_lt"] = wavg(am < MARGIN_MIN, w)
    r["ties_case4_class_V"] = [float(x) for x in vclass[p4 == -1]]
    r["ties_case4_pred"] = [int(x) for x in pred[p4 == -1]]

    # --- upper rail headroom (all op-amp outputs on V+; super-diode at op-amp output)
    tops = np.max([np.maximum.reduce([per[k]["pre"], per[k]["diode_opout"], per[k]["post"]])
                   for k in KEYS], axis=0)
    head = VPOS - tops
    r["headroom_min"] = float(head.min())
    r["headroom_lt"] = int(np.sum(w * (head < HEADROOM_MIN)))
    head_by_stage = {
        "add-sum": float(VPOS - max(per[k]["pre"].max() for k in KEYS)),
        "ideal-diode": float(VPOS - max(per[k]["diode_opout"].max() for k in KEYS)),
        "follower": float(VPOS - max(per[k]["post"].max() for k in KEYS)),
    }
    r["headroom_by_stage"] = head_by_stage
    r["lower_sat"] = {k: int(np.sum(w * per[k]["lower_sat"])) for k in KEYS}

    # --- comparator inputs vs absolute maximum rating
    cin_max = np.maximum(per["o0"]["post"], per["o1"]["post"])
    cin_min = np.minimum(per["o0"]["post"], per["o1"]["post"])
    if oc["ds_vin_absmax_hi_from_vdd"] is None:
        r["comp_absmax"] = None
        abs_viol = np.zeros(n, bool)
    else:
        hi = VCC + oc["ds_vin_absmax_hi_from_vdd"]
        lo = 0.0 + oc["ds_vin_absmax_lo_from_vss"]
        abs_viol = (cin_max > hi) | (cin_min < lo)
        r["comp_absmax"] = {"limit_hi": hi, "limit_lo": lo, "max_in": float(cin_max.max()),
                            "n_viol": int(np.sum(w * abs_viol))}

    # --- input common-mode range per stage (in+ ; comparator: in+ and in-)
    vicm = {}
    flags = {}
    for stage in STAGES:
        if oc["ds_vicm_hi_from_vdd"] is None:
            vicm[stage] = None
            flags[f"vicm_{stage}"] = np.zeros(n, bool)
            continue
        vss, vdd = (0.0, VCC) if stage == "comparator" else (VNEG, VPOS)
        lo, hi = vss + oc["ds_vicm_lo_from_vss"], vdd + oc["ds_vicm_hi_from_vdd"]
        viol = np.zeros(n, bool)
        for inst in stages[stage]:
            nets = ([oa[inst]["inp"], oa[inst]["inn"]] if stage == "comparator"
                    else [oa[inst]["inp"]])
            for net in nets:
                x = V(net)
                viol |= (x < lo) | (x > hi)
        vicm[stage] = {"range": [lo, hi], "n_viol": int(np.sum(w * viol))}
        flags[f"vicm_{stage}"] = viol
    r["vicm"] = vicm

    # --- output currents per stage
    cur = {}
    iout = {}
    for stage in STAGES:
        imax, n_lim = 0.0, np.zeros(n, bool)
        for inst in stages[stage]:
            i = -p2_load.ix(data, inst, "out")
            iout[inst] = i
            imax = max(imax, float(np.abs(i).max()))
            n_lim |= np.abs(i) >= ILIM_FRAC * oc["ilimit"]
        cur[stage] = {"max_abs_A": imax, "n_ilimit": int(np.sum(w * n_lim))}
        flags[f"ilimit_{stage}"] = n_lim
    r["iout"] = cur

    # --- supply currents
    ip = -data["i(v+)"]
    im = data["i(v-)"]
    ic = -data["i(vcc)"]
    d1 = sum(data[f"i(d1_{st[k]['diode'].lower()})"] for k in KEYS)
    n_main = 12
    r["supply"] = {
        "I(V+)": (wavg(ip, w), float(ip.max())), "I(V-)": (wavg(im, w), float(im.max())),
        "I(VCC)": (wavg(ic, w), float(ic.max())), "D1_clamp_sum": (wavg(d1, w), float(d1.max())),
        "Iq_typ": oc["ds_iq_typ"], "Iq_max": oc["ds_iq_max"], "n_main": n_main,
    }
    r["pred"] = pred
    r["margin"] = margin
    r["per"] = per
    r["flags"] = dict(flags, comp_absmax=abs_viol, class_undefined=pred == -1,
                      headroom_lt=head < HEADROOM_MIN)
    r["err_rows"] = err_rows
    r["data"] = data
    r["iout_arr"] = iout
    r["d1"] = d1
    r["ok"] = {
        "agree": r["agree_case4"] >= AGREE_MIN,
        "margin": r["margin_min"] >= MARGIN_MIN,
        "headroom": r["headroom_min"] >= HEADROOM_MIN,
        "comp_absmax": True if r["comp_absmax"] is None else r["comp_absmax"]["n_viol"] == 0,
    }
    return r


def write_per_pattern(r):
    w, c1, sel = r["w"], r["c1"], r["sel"]
    vnames = sorted(k for k in r["data"] if k.startswith("v("))
    inames = sorted(r["iout_arr"])
    fl = sorted(r["flags"])
    path = P2 / f"per_pattern_{r['run']}.csv"
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["pattern_id", "count", "pred_case4", "pred_0s", "pred", "margin_V"]
                    + vnames + [f"iout({i})" for i in inames] + ["i_d1_sum", "i(v+)", "i(v-)",
                                                                   "i(vcc)"] + fl)
        for p in range(len(w)):
            wr.writerow([sel[p], int(w[p]), c1["4__pred"][p], c1["0s__pred"][p], r["pred"][p],
                         f"{r['margin'][p]:.6g}"]
                        + [f"{r['data'][k][p]:.6g}" for k in vnames]
                        + [f"{r['iout_arr'][i][p]:.6g}" for i in inames]
                        + [f"{r['d1'][p]:.6g}"]
                        + [f"{r['data'][k][p]:.6g}" for k in ("i(v+)", "i(v-)", "i(vcc)")]
                        + [int(r["flags"][k][p]) for k in fl])


def fig_margin(config, runs):
    fig, axs = plt.subplots(1, len(runs), figsize=(4.6 * len(runs), 3.2), squeeze=False)
    for ax, r in zip(axs[0], runs):
        w = r["w"]
        am = np.abs(r["margin"])
        ax.hist(am, bins=np.linspace(0, max(am.max() * 1.02, 0.5), 61), weights=w, color=C1,
                edgecolor=SURFACE, linewidth=0.5)
        ax.axvline(MARGIN_MIN, color=INK2, linestyle="--", linewidth=1)
        ax.text(MARGIN_MIN, ax.get_ylim()[1] * 0.95, f" {MARGIN_MIN} V", color=INK2, va="top",
                fontsize=8)
        ax.set_title(f"Vos = {r['vos']} V  ({int(np.sum(w * (am < MARGIN_MIN)))} samples "
                     f"< {MARGIN_MIN} V)", fontsize=9)
        ax.set_xlabel("|V(L1_P1) − V(L1_P0)| [V]")
        ax.set_ylabel("samples")
    fig.suptitle(f"{config}: comparator input margin (LTspice .op)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / f"margin_hist_{config}.png", dpi=130)
    plt.close(fig)


def fig_scatter(config, runs):
    fig, axs = plt.subplots(2, 4, figsize=(12, 6))
    colors = (C1, C2)
    for j, key in enumerate(KEYS):
        for i, stage in enumerate(("pre", "post")):
            ax = axs[i, j]
            lo, hi = np.inf, -np.inf
            for r, col in zip(runs, colors):
                x = r["c1"][f"4__{key}_{stage}"]
                y = r["per"][key][stage]
                lo, hi = min(lo, x.min(), y.min()), max(hi, x.max(), y.max())
                ax.scatter(x, y, s=5, color=col, linewidths=0, label=f"Vos={r['vos']} V",
                           zorder=2)
            ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=0.8, zorder=1)
            ax.set_title(f"{key} {stage}-activation", fontsize=9)
            ax.set_xlabel("case 4 (Python) [V]")
            ax.set_ylabel(f"{config} [V]")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", frameon=False, markerscale=2)
    fig.suptitle(f"{config} vs case 4 (one dot per unique pattern; line = y = x)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.9, 0.96))
    fig.savefig(FIG / f"layer_scatter_{config}.png", dpi=130)
    plt.close(fig)


def md_table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    return s + "".join("| " + " | ".join(str(c) for c in row) + " |\n" for row in rows)


def ma(x):
    return f"{x * 1e3:.3g} mA"


def write_summary(R, ops, w):
    pf = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    s = "# Phase 2 結果サマリー:ケース5(実オペアンプ IC)\n\n"
    s += ("- 基準回路:ケース4(E 系列丸め版、R116 = 1 mΩ、R75 = 68k、R81 = 560k、R100 = 8k)。"
          "電源は +5/−1 V、コンパレータは VCC 3.3 V/GND。\n"
          "- LTspice 24.1.7 で `.op` + `.step`(4153 の一意パターン)を実行し、"
          f"件数で重み付けして {int(w.sum())} 件相当で集計した。"
          "オペアンプは UniversalOpAmp2 level2、ダイオードは 1N4007。"
          "パラメータと出典は `spec_table.md` を参照。\n"
          "- 分類は CLASS 出力の論理レベルで判定した(≥ 2.0 V なら 1、≤ 0.8 V なら 0、"
          "その間は未確定で不一致として数える)。ケース4でタイのパターンは不一致として数える。\n"
          "- MCP6002 は、電源 +5/−1 V(合計 6.0 V)がデータシートの動作範囲の上限にあたる"
          "(特性保証は 5.5 V まで)。\n\n")

    sub = [r for r in R if r["run"] in SUBSET_RUNS]
    if sub:
        s += "## NJU7032:1パターンずつの `.op`(部分集合)\n\n"
        s += ("`.op` + `.step` では収束しなかった(1 時間で打ち切り)。そのため、マージンの小さい順の"
              "上位 500 パターンと、それ以外から無作為に選んだ 500 パターン(seed = 0)を、"
              "1パターン = 1ジョブの `.op` で解いた(`.options gmin=1e-10`、1ジョブ 30 秒で打ち切り)。"
              "以下の NJU7032sub の値は、**収束したパターンだけ**での集計。\n\n")
        rows = []
        for r in sub:
            g = r["groups"]
            got = set(int(x) for x in r["sel"])
            for grp in ("top", "rand"):
                ids = [int(k) for k, v in g.items() if v == grp]
                ok = [i for i in ids if i in got]
                wtot = sum(int(r["c1_full_counts"][i]) for i in ids)
                wok = sum(int(r["c1_full_counts"][i]) for i in ok)
                m = np.isin(r["sel"], ok)
                ag = wavg((r["pred"][m] == r["c1"]["4__pred"][m]) & (r["c1"]["4__pred"][m] != -1),
                          r["w"][m]) if m.any() else float("nan")
                rows.append((r["run"], grp, f"{len(ok)} / {len(ids)}", f"{wok} / {wtot}",
                             f"{ag:.2%}"))
        s += md_table(["構成", "群", "収束(パターン)", "収束(件)", "ケース4 との一致率(収束分)"],
                      rows)
        s += "\n"

    s += "## 判定表\n\n"
    rows = []
    for r in R:
        ok = r["ok"]
        cab = ("—" if r["comp_absmax"] is None else
               f"{r['comp_absmax']['max_in']:.2f} V / 上限 {r['comp_absmax']['limit_hi']:.1f} V"
               f"({r['comp_absmax']['n_viol']} 件) {pf(ok['comp_absmax'])}")
        label = r["run"] + (f"(収束 {r['n_ok']}/{r['n_sim']} パターン、{r['samples_ok']} 件)"
                            if r["run"] in SUBSET_RUNS else "")
        rows.append((label, f"{r['agree_case4']:.2%} {pf(ok['agree'])}",
                     f"{r['agree_0s']:.2%}", r["class_undefined"],
                     f"{r['margin_min'] * 1e3:.1f} mV {pf(ok['margin'])}",
                     " / ".join(f"{x:.3f}" for x in r["margin_p"]), f"{r['margin_lt']:.2%}",
                     f"{r['headroom_min']:.3f} V {pf(ok['headroom'])}", cab,
                     "PASS" if all(ok.values()) else "FAIL"))
    s += md_table(["構成", "ケース4 との一致率", "0s との一致率", "CLASS 未確定(件)",
                   "最小マージン", "マージン p1/p5/p50 [V]", "0.3 V 未満", "上側レール余裕(最小)",
                   "コンパレータ入力の最大値 / 絶対最大定格", "総合"], rows)

    s += "\n## 失敗要因の内訳\n\n### 出力電流(最大値と ilimit 到達件数)\n\n"
    rows = []
    for r in R:
        il = ops["configs"][r["config"]]["ilimit"]
        rows.append((r["run"], ma(il)) + tuple(
            f"{ma(r['iout'][st]['max_abs_A'])} ({r['iout'][st]['n_ilimit']})" for st in STAGES))
    s += md_table(["構成", "ilimit"] + [f"{st}" for st in STAGES], rows)
    s += "\n括弧内は、その段のいずれかのオペアンプが ilimit の 98% 以上に達したサンプル数。\n"

    s += "\n### 入力同相範囲の違反件数(段ごと、in+。コンパレータは in+ と in−)\n\n"
    rows = []
    for r in R:
        if r["vicm"]["add-sum"] is None:
            rows.append((r["run"],) + ("—",) * 4)
            continue
        rows.append((r["run"],) + tuple(
            f"{r['vicm'][st]['n_viol']}(範囲 {r['vicm'][st]['range'][0]:g}〜"
            f"{r['vicm'][st]['range'][1]:g} V)" for st in STAGES))
    s += md_table(["構成"] + list(STAGES), rows)
    s += ("\n入力同相範囲の違反と位相反転は UniversalOpAmp2 でモデル化されていないので、"
          "違反があるサンプルの結果は実機での確認が必要(合否判定には使わない)。\n")

    s += "\n### 上側レール余裕(段ごとの最小値)と下側飽和の件数\n\n"
    rows = [(r["run"],) + tuple(f"{r['headroom_by_stage'][k]:.3f} V" for k in
                                ("add-sum", "ideal-diode", "follower"))
            + (r["headroom_lt"],) + tuple(r["lower_sat"][k] for k in KEYS) for r in R]
    s += md_table(["構成", "add-sum", "ideal-diode(オペアンプ出力端)", "follower",
                   "0.3 V 未満(件)", "下側飽和 h0", "h1", "o0", "o1"], rows)

    s += "\n## 電源電流\n\n"
    s += ("モデルは静止電流を含まないので、Iq/ch × ch 数を加算した(V+ と V− に 12 ch、"
          "VCC に 1 ch。typ 値で計算し、括弧内は max 値)。D1 のクランプ電流は"
          "スーパーダイオードの D1(GND → オペアンプ出力)を流れる電流の 4 個分の合計で、"
          "オペアンプを経由して V− に流れ込む(I(V−) の内訳)。\n\n")
    rows = []
    for r in R:
        sp = r["supply"]
        q, qm, nm = sp["Iq_typ"], sp["Iq_max"], sp["n_main"]
        rows.append((r["run"],
                     f"{ma(sp['I(V+)'][0] + nm * q)} / {ma(sp['I(V+)'][1] + nm * q)}"
                     f"({ma(sp['I(V+)'][1] + nm * qm)})",
                     f"{ma(sp['I(V-)'][0] + nm * q)} / {ma(sp['I(V-)'][1] + nm * q)}"
                     f"({ma(sp['I(V-)'][1] + nm * qm)})",
                     f"{ma(sp['D1_clamp_sum'][0])} / {ma(sp['D1_clamp_sum'][1])}",
                     f"{ma(sp['I(VCC)'][0] + q)} / {ma(sp['I(VCC)'][1] + q)}"
                     f"({ma(sp['I(VCC)'][1] + qm)})"))
    s += md_table(["構成", "V+ 平均 / 最大", "V− 平均 / 最大", "うち D1 クランプ 平均 / 最大",
                   "VCC 平均 / 最大"], rows)
    s += ("\nVCC の電流には、バイアス抵抗(VCC に接続された重み抵抗)の電流も含まれる。"
          "画素入力の電流は含まない。\n")

    s += "\n## CLASS 出力\n\n"
    rows = []
    for r in R:
        t = r["ties_case4_class_V"]
        rows.append((r["run"], r["class_undefined"], r["class_undefined_patterns"],
                     f"{min(t):.3f}〜{max(t):.3f} V({len(t)} パターン)" if t else "—",
                     ", ".join(
                         {1: "1", 0: "0", -1: "未確定"}[x] for x in sorted(set(
                             r["ties_case4_pred"])))))
    s += md_table(["構成", "論理レベル未確定(件)", "同(パターン数)",
                   "ケース4 のタイのパターンでの CLASS 電圧", "タイでの判定"], rows)

    s += "\n## Vos の符号による差(+max と −max の間で予測が反転した件数)\n\n"
    rows = []
    by = {r["run"]: r for r in R}
    for c in ("NJU7032sub", "NJU7062", "MCP6002"):
        a, b = by.get(f"{c}_vosp"), by.get(f"{c}_vosn")
        if a is None or b is None:
            continue
        common, ia, ib = np.intersect1d(a["sel"], b["sel"], return_indices=True)
        diff = a["pred"][ia] != b["pred"][ib]
        wc = a["w"][ia]
        rows.append((c, f"{int(np.sum(wc * diff))} / {int(wc.sum())}",
                     f"{int(diff.sum())} / {len(common)}",
                     f"{float(np.max(np.abs(a['margin'][ia] - b['margin'][ib]))) * 1e3:.1f} mV"))
    s += md_table(["IC", "反転(件 / 比較した件数)", "反転(パターン数 / 比較したパターン数)",
                   "最大 Δマージン"], rows)
    s += "\nNJU7032sub は、Vos の両条件で収束したパターンの共通部分で比較した。\n"

    s += "\n## 層ごとの誤差(ケース4 に対する最大絶対値 [mV]、活性化前/ReLU 後)\n\n"
    rows = []
    for r in R:
        d = {(e["neuron"], e["stage"]): e["max_abs_V"] for e in r["err_rows"]}
        rows.append((r["run"],) + tuple(f"{d[(k, 'pre')] * 1e3:.1f} / {d[(k, 'post')] * 1e3:.1f}"
                                        for k in KEYS))
    s += md_table(["構成"] + list(KEYS), rows)
    s += ("\n活性化前は、下側飽和のサンプル(ケース4 または LTspice の add-sum 出力が"
          "V− + rail + 20 mV 以下)を除いた。平均と標準偏差は `layer_error_phase2.csv` を参照。\n")

    f = PROJECT / "config" / "phase2_findings.md"
    s += "\n## 所見\n\n" + (f.read_text(encoding="utf-8") if f.exists() else "(未記入)\n")
    s += ("\n## 図と出力物\n\n- `figures/margin_hist_<IC>.png`、`figures/layer_scatter_<IC>.png`\n"
          "- `per_pattern_<config>_<vos>.csv`、`layer_error_phase2.csv`、`supply_current.csv`\n"
          "- `netlists/`、`work_copy.asc`、`spec_table.md`\n")
    (P2 / "summary_phase2.md").write_text(s, encoding="utf-8")


def run_complete(run):
    """All chunks finished (log has 'Total elapsed time')."""
    d = p2_load.RUNS / run
    logs = sorted(d.glob("chunk_*.log"))
    cirs = sorted(d.glob("chunk_*.cir"))
    return (bool(cirs) and len(logs) == len(cirs) and all(
        "Total elapsed time" in f.read_text(errors="ignore") for f in logs))


def main():
    ops = json.loads((PROJECT / "config" / "opamps.json").read_text())
    pats = np.load(P1 / "patterns.npz")
    c1 = np.load(P1 / "case_results.npz")
    w = pats["counts"].astype(float)
    FIG.mkdir(parents=True, exist_ok=True)
    runs = [r for r in RUN_ORDER if run_complete(r) or (
        r in SUBSET_RUNS and (p2_load.RUNS / r / "wall.txt").exists())]
    R = [analyse_run(r, ops, pats, c1) for r in runs]

    with open(P2 / "layer_error_phase2.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(R[0]["err_rows"][0]))
        wr.writeheader()
        for r in R:
            wr.writerows(r["err_rows"])
    with open(P2 / "supply_current.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["run", "quantity", "mean_A_sim", "max_A_sim", "iq_added_typ_A",
                     "iq_added_max_A", "mean_A_total_typ", "max_A_total_typ", "max_A_total_iqmax"])
        for r in R:
            sp = r["supply"]
            for qn, nch in (("I(V+)", sp["n_main"]), ("I(V-)", sp["n_main"]), ("I(VCC)", 1),
                            ("D1_clamp_sum", 0)):
                m, mx = sp[qn]
                wr.writerow([r["run"], qn, m, mx, nch * sp["Iq_typ"], nch * sp["Iq_max"],
                             m + nch * sp["Iq_typ"], mx + nch * sp["Iq_typ"],
                             mx + nch * sp["Iq_max"]])
    for r in R:
        write_per_pattern(r)
        nd = P2 / "netlists" / r["run"]
        nd.mkdir(parents=True, exist_ok=True)
        src = p2_load.RUNS / r["run"]
        for f in [*src.glob("chunk_*.cir"), *src.glob("chunk_*.log"), src / "manifest.json",
                  src / "circuit_info.json", src / "timing.csv", src / "wall.txt"]:
            shutil.copy2(f, nd / f.name)
    for c in ("V1", "NJU7032", "NJU7062", "MCP6002"):
        rr = [r for r in R if r["config"] == c]
        if rr:
            fig_margin(c, rr)
            fig_scatter(c, rr)
    write_summary(R, ops, w)
    keep = ("run", "agree_case4", "agree_0s", "class_undefined", "margin_min", "margin_p",
            "margin_lt", "headroom_min", "headroom_by_stage", "lower_sat", "comp_absmax", "vicm",
            "iout", "supply", "ties_case4_class_V", "ok")
    (P2 / "run_state_phase2.json").write_text(json.dumps(
        [{k: r[k] for k in keep} for r in R], indent=1, default=float))
    print((P2 / "summary_phase2.md").read_text())


if __name__ == "__main__":
    main()
