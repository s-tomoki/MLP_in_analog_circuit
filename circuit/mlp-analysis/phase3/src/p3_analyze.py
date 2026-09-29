"""Phase 3 Step D: aggregate X0..X3 (x10, opened paths) LTspice runs and compare.

Reuses src/p2_analyze.analyse_run unchanged (imported). Its reference arrays are supplied here:
  4__pred / 0s__pred       case-4 / 0s predictions (judgement baseline, as in Phase 2)
  4__<neuron>_<pre|post>  Python ideal of the SAME condition X* (viewpoint 2: IC non-ideality)
Viewpoints: (1) opening X1..X3 vs X0, (2) LTspice vs Python ideal, (3) X0 (x10) vs Phase 2 (x1).
"""

import csv
import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import p3_common as pc  # noqa: E402,I001  (sets sys.path for the Phase 1/2 modules)
import p2_analyze as p2a  # noqa: E402
import p2_load  # noqa: E402
import p2_raw  # noqa: E402

RUNS3 = pc.PROJECT / "work" / "p3_runs"
RUNS2 = pc.PROJECT / "work" / "p2_runs"
FIG = pc.OUT / "figures"
KEYS = p2a.KEYS
CORE = None
ICS = ("NJU7032", "NJU7062", "MCP6002")
VOS = ("vosp", "vosn")
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK2 = p2a.INK2
SURFACE = p2a.SURFACE


class Ref(dict):
    """dict with the `.files` attribute analyse_run expects from an npz."""

    @property
    def files(self):
        return list(self.keys())


def ref_arrays(c1, py, cond):
    r = Ref({"4__pred": c1["4__pred"], "0s__pred": c1["0s__pred"]})
    for k in KEYS:
        for s in ("pre", "post"):
            r[f"4__{k}_{s}"] = py[f"{cond}__{k}_{s}"]
    return r


def run_state(run_dir):
    """'full' (all chunks finished), 'aborted' (timeouts), or None (missing)."""
    t = run_dir / "timing.csv"
    if not (run_dir / "wall.txt").exists() or not t.exists():
        return None
    codes = [ln.split(",")[3] for ln in t.read_text().splitlines()[1:]]
    return "full" if all(c == "0" for c in codes) else "aborted"


_CHUNK_OK = p2_load.chunk_ok


def core_subset():
    """The 100-pattern fallback set (50 top + 50 random, nested in the 1000-pattern set)."""
    import p3_netlist
    pats, _ = p3_netlist.select_subset(p3_netlist.load_patterns(), 50, 50, 0)
    return {p for p, _ in pats}


def analyse(run, runs_dir, ops, pats, ref, restrict=None):
    """restrict: set of pattern ids; all other patterns are masked out (NaN) after loading."""
    p2_load.RUNS = runs_dir
    info = {}
    man = json.loads((runs_dir / run / "manifest.json").read_text())
    ids_all = [p for c in man["chunks"] for p in c["pattern_ids"]]
    if restrict is not None:
        ok = {p for c in man["chunks"] if _CHUNK_OK(runs_dir / run, c["name"])
              for p in c["pattern_ids"]}
        info = {"attempted_all": len(ids_all), "converged_all": len(ok)}
        orig = p2_load.load_run

        def masked(*a, **k):
            data, *rest = orig(*a, **k)
            drop = np.array([i not in restrict for i in range(len(data["v(class)"]))])
            for v in data.values():
                v[drop] = np.nan
            return (data, *rest)
        p2_load.load_run = masked
    try:
        r = p2a.analyse_run(run, ops, pats, ref)
    finally:
        if restrict is not None:
            p2_load.load_run = orig
    if restrict is not None:
        r["n_sim"] = len(set(ids_all) & set(restrict))
        r["subset_info"] = info
    r["runs_dir"] = runs_dir
    return r


def pixel_currents(r):
    d = r["data"]
    names = [k for k in d if k.startswith("i(v_in_")]
    per = {k[2:-1].upper(): float(np.abs(d[k]).max()) for k in names}  # i(v_in_10) -> V_IN_10
    ah_path = r["runs_dir"] / r["run"] / "allhigh.raw"
    total = None
    if ah_path.exists() and ah_path.stat().st_size > 0:
        log = (r["runs_dir"] / r["run"] / "allhigh.log")
        if log.exists() and "Total elapsed time" in log.read_text(errors="ignore"):
            ah = {k.lower(): v[0] for k, v in p2_raw.read_raw(ah_path).items()}
            total = float(sum(-ah[k] for k in ah if k.startswith("i(v_in_")))
    return per, total


def pred_changes(p, q):
    """p relative to q (tie / undefined = -1 is its own class)."""
    return {"changed": p != q, "flip": (p != q) & (p != -1) & (q != -1),
            "new_tie": (p == -1) & (q != -1), "un_tie": (p != -1) & (q == -1)}


def common(a, b):
    c, ia, ib = np.intersect1d(a["sel"], b["sel"], return_indices=True)
    return c, ia, ib


def write_per_pattern(r, name):
    w, c1, sel = r["w"], r["c1"], r["sel"]
    vnames = sorted(k for k in r["data"] if k.startswith("v("))
    inames = sorted(r["iout_arr"])
    pix = sorted((k for k in r["data"] if k.startswith("i(v_in_")), key=lambda k: int(k[7:-1]))
    fl = sorted(r["flags"])
    with open(pc.OUT / f"per_pattern_{name}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["pattern_id", "count", "pred_case4", "pred_0s", "pred", "margin_V"]
                    + vnames + [f"iout({i})" for i in inames]
                    + ["i_d1_sum", "i(v+)", "i(v-)", "i(vcc)"] + pix + fl)
        for p in range(len(w)):
            wr.writerow([sel[p], int(w[p]), c1["4__pred"][p], c1["0s__pred"][p], r["pred"][p],
                         f"{r['margin'][p]:.6g}"]
                        + [f"{r['data'][k][p]:.6g}" for k in vnames]
                        + [f"{r['iout_arr'][i][p]:.6g}" for i in inames]
                        + [f"{r['d1'][p]:.6g}"]
                        + [f"{r['data'][k][p]:.6g}" for k in ("i(v+)", "i(v-)", "i(vcc)")]
                        + [f"{r['data'][k][p]:.6g}" for k in pix]
                        + [int(r["flags"][k][p]) for k in fl])


# ------------------------------------------------------------------ figures
def fig_margin(ic, rr):
    conds = [c for c in pc.CONDS if any(k[0] == c for k in rr)]
    fig, axs = plt.subplots(len(conds), 2, figsize=(9.5, 2.6 * len(conds)), squeeze=False)
    for i, cond in enumerate(conds):
        for j, vos in enumerate(VOS):
            ax = axs[i, j]
            r = rr.get((cond, vos))
            if r is None:
                ax.axis("off")
                continue
            am, w = np.abs(r["margin"]), r["w"]
            ax.hist(am, bins=np.linspace(0, max(am.max() * 1.02, 0.5), 61), weights=w, color=C1,
                    edgecolor=SURFACE, linewidth=0.5)
            ax.axvline(p2a.MARGIN_MIN, color=INK2, linestyle="--", linewidth=1)
            cov = "" if r["n_ok"] == 4153 else f", {r['n_ok']} patterns"
            ax.set_title(f"{cond} {vos}{cov}: {int(np.sum(w * (am < p2a.MARGIN_MIN)))} samples "
                         f"< {p2a.MARGIN_MIN} V", fontsize=9)
            ax.set_xlabel("|V(L1_P1) − V(L1_P0)| [V]")
            ax.set_ylabel("samples")
    fig.suptitle(f"{ic}: comparator input margin (x10)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / f"margin_hist_{ic}.png", dpi=120)
    plt.close(fig)


def fig_scatter_vs_x0(ic, rr, vos="vosp"):
    x0 = rr.get(("X0", vos))
    if x0 is None:
        return
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
    for j, key in enumerate(KEYS):
        ax = axs[j]
        lo, hi = np.inf, -np.inf
        for cond, col in zip(("X1", "X2", "X3"), (C1, C2, C3)):
            r = rr.get((cond, vos))
            if r is None:
                continue
            _, ia, ib = common(r, x0)
            x, y = x0["per"][key]["post"][ib], r["per"][key]["post"][ia]
            lo, hi = min(lo, x.min(), y.min()), max(hi, x.max(), y.max())
            ax.scatter(x, y, s=5, color=col, linewidths=0, label=cond, zorder=2)
        ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=0.8, zorder=1)
        ax.set_title(f"{key} post-activation", fontsize=9)
        ax.set_xlabel("X0 [V]")
        ax.set_ylabel("X1–X3 [V]")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", frameon=False, markerscale=2)
    fig.suptitle(f"{ic} ({vos}): opened conditions vs X0 (LTspice, one dot per pattern)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.92, 0.93))
    fig.savefig(FIG / f"layer_scatter_vs_X0_{ic}.png", dpi=120)
    plt.close(fig)


def fig_delta(label, deltas, weights, fname):
    """Distribution of Δ = margin − margin(case 4) per condition."""
    conds = [c for c in pc.CONDS if c in deltas]
    fig, axs = plt.subplots(1, len(conds), figsize=(3.4 * len(conds), 3.0), squeeze=False)
    for ax, cond in zip(axs[0], conds):
        d = deltas[cond] * 1e3
        lim = max(abs(d).max(), 1.0)
        ax.hist(d, bins=np.linspace(-lim, lim, 61), weights=weights[cond], color=C1,
                edgecolor=SURFACE, linewidth=0.5)
        ax.set_yscale("log")
        ax.set_title(f"{cond}: max |Δ| = {abs(d).max():.0f} mV", fontsize=9)
        ax.set_xlabel("Δ margin vs case 4 [mV]")
        ax.set_ylabel("samples (log)")
    fig.suptitle(f"{label}: Δ(V(L1_P1) − V(L1_P0)) relative to case 4 (Python, x1)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    FIG.mkdir(parents=True, exist_ok=True)
    ops = json.loads((pc.PROJECT / "config" / "opamps.json").read_text())
    pats = np.load(pc.P1 / "patterns.npz")
    c1 = np.load(pc.P1 / "case_results.npz")
    py = np.load(pc.OUT / "python_ideal.npz")
    stepA = json.loads((pc.OUT / "stepA_report.json").read_text())
    w_full = pats["counts"].astype(float)

    # ---- load all Phase 3 runs (full .step run, else the subset fallback restricted to the
    #      common 100-pattern set so that all conditions are compared on the same patterns)
    global CORE
    CORE = core_subset()
    R = {}   # (config, cond, vos) -> result
    source = {}
    for cond in pc.CONDS:
        run = f"V1_{cond}_vos0"
        if run_state(RUNS3 / run) == "full":
            R[("V1", cond, "vos0")] = analyse(run, RUNS3, ops, pats, ref_arrays(c1, py, cond))
            source[("V1", cond, "vos0")] = "full"
        for ic in ICS:
            for vos in VOS:
                run = f"{ic}_{cond}_{vos}"
                st = run_state(RUNS3 / run)
                comb = f"{ic}sub_{cond}stepfill_{vos}"  # .step chunks + per-pattern fill of a stuck chunk
                if run_state(RUNS3 / comb) == "full":
                    R[(ic, cond, vos)] = analyse(comb, RUNS3, ops, pats, ref_arrays(c1, py, cond))
                    source[(ic, cond, vos)] = "full(.step + fill)"
                elif st == "full":
                    R[(ic, cond, vos)] = analyse(run, RUNS3, ops, pats, ref_arrays(c1, py, cond))
                    source[(ic, cond, vos)] = "full"
                elif st == "aborted" and run_state(RUNS3 / f"{ic}sub_{cond}_{vos}"):
                    sub = f"{ic}sub_{cond}_{vos}"
                    R[(ic, cond, vos)] = analyse(sub, RUNS3, ops, pats, ref_arrays(c1, py, cond),
                                                 restrict=CORE)
                    source[(ic, cond, vos)] = "subset"
    # ---- Phase 2 (x1) runs for viewpoint 3
    R2 = {}
    for ic in ICS:
        for vos in VOS:
            run = f"{ic}_{vos}" if ic != "NJU7032" else f"NJU7032sub_{vos}"
            if (RUNS2 / run / "manifest.json").exists():
                R2[(ic, vos)] = analyse(run, RUNS2, ops, pats, c1,
                                        restrict=CORE if ic == "NJU7032" else None)

    # ---- viewpoint 3 for subset ICs: compare x1 and x10 on the patterns converged in BOTH
    #      (convergence at x10 is strongly biased towards near-boundary patterns)
    R2c, R3c = {}, {}
    for ic in ICS:
        for vos in VOS:
            a, b = R2.get((ic, vos)), R.get((ic, "X0", vos))
            if a is None or b is None or source[(ic, "X0", vos)] != "subset":
                continue
            inter = set(int(x) for x in a["sel"]) & set(int(x) for x in b["sel"])
            R2c[(ic, vos)] = analyse(a["run"], RUNS2, ops, pats, c1, restrict=inter)
            R3c[(ic, vos)] = analyse(b["run"], RUNS3, ops, pats,
                                     ref_arrays(c1, py, "X0"), restrict=inter)

    # ---- outputs per run
    rows_err, rows_sup, rows_pix, judge = [], [], [], []
    for (cfg, cond, vos), r in R.items():
        name = f"{cfg}_{cond}_{vos}"
        write_per_pattern(r, name)
        for e in r["err_rows"]:
            rows_err.append({"config": cfg, "cond": cond, "vos": vos,
                             "ref": "python_ideal_same_cond", **{k: v for k, v in e.items()
                                                                if k != "run"}})
        sp = r["supply"]
        for qn, nch in (("I(V+)", sp["n_main"]), ("I(V-)", sp["n_main"]), ("I(VCC)", 1),
                        ("D1_clamp_sum", 0)):
            m, mx = sp[qn]
            rows_sup.append({"config": cfg, "cond": cond, "vos": vos, "quantity": qn,
                             "mean_A_sim": m, "max_A_sim": mx,
                             "iq_added_typ_A": nch * sp["Iq_typ"],
                             "max_A_total_typ": mx + nch * sp["Iq_typ"],
                             "max_A_total_iqmax": mx + nch * sp["Iq_max"]})
        per, total = pixel_currents(r)
        r["pix_per"], r["pix_allhigh"] = per, total
        rows_pix.append({"config": cfg, "cond": cond, "vos": vos, "source": source[(cfg, cond, vos)],
                         "max_per_pixel_uA": max(per.values()) * 1e6,
                         "max_pixel": max(per, key=per.get),
                         "allhigh_total_uA": None if total is None else total * 1e6,
                         **{f"{k}_max_uA": v * 1e6 for k, v in sorted(
                             per.items(), key=lambda kv: int(kv[0].split("_")[-1]))}})
    for (cfg, cond, vos), r in R.items():
        # viewpoint 2: LTspice vs Python ideal of the same condition (prediction level)
        ppy = py[f"{cond}__pred"][r["sel"]]
        ch = pred_changes(r["pred"], ppy)
        r["vs_py"] = {k: int(np.sum(r["w"] * v)) for k, v in ch.items()}
        # viewpoint 1: vs X0 (same IC / vos, LTspice)
        x0 = R.get((cfg, "X0", vos))
        if x0 is not None and cond != "X0":
            _, ia, ib = common(r, x0)
            ch = pred_changes(r["pred"][ia], x0["pred"][ib])
            r["vs_x0"] = {k: int(np.sum(r["w"][ia] * v)) for k, v in ch.items()}
            r["vs_x0"]["n_samples"] = int(r["w"][ia].sum())
            r["vs_x0"]["max_dmargin_mV"] = float(np.abs(r["margin"][ia] - x0["margin"][ib]).max()
                                                 * 1e3)
            r["vs_x0"]["post_max_abs_mV"] = {
                k: float(np.abs(r["per"][k]["post"][ia] - x0["per"][k]["post"][ib]).max() * 1e3)
                for k in KEYS}
        judge.append((cfg, cond, vos, r))

    with open(pc.OUT / "layer_error_phase3.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_err[0]))
        wr.writeheader()
        wr.writerows(rows_err)
        # viewpoint 1 (LTspice vs X0) rows
    with open(pc.OUT / "layer_error_phase3_vs_X0.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["config", "cond", "vos", "neuron", "post_max_abs_mV_vs_X0_ltspice"])
        for (cfg, cond, vos), r in R.items():
            for k, v in r.get("vs_x0", {}).get("post_max_abs_mV", {}).items():
                wr.writerow([cfg, cond, vos, k, f"{v:.3f}"])
    with open(pc.OUT / "supply_current_phase3.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_sup[0]))
        wr.writeheader()
        wr.writerows(rows_sup)
    with open(pc.OUT / "pixel_current.csv", "w", newline="") as f:
        keys = sorted({k for r in rows_pix for k in r}, key=lambda k: (
            k.startswith("V_IN_"), int(k.split("_")[2]) if k.startswith("V_IN_") else 0, k))
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows_pix)

    # ---- figures
    for ic in ("V1",) + ICS:
        rr = {(c, v): r for (cfg, c, v), r in R.items() if cfg == ic}
        if rr:
            fig_margin(ic, rr)
            fig_scatter_vs_x0(ic, rr, "vos0" if ic == "V1" else "vosp")
    c4m = c1["4__margin"]
    fig_delta("Python ideal (x10)", {c: py[f"{c}__margin"] - c4m for c in pc.CONDS},
              {c: w_full for c in pc.CONDS}, "delta_hist_python.png")
    for ic in ("V1",) + ICS:
        vos = "vos0" if ic == "V1" else "vosp"
        d, ww = {}, {}
        for c in pc.CONDS:
            r = R.get((ic, c, vos))
            if r is not None:
                d[c] = r["margin"] - c4m[r["sel"]]
                ww[c] = r["w"]
        if d:
            fig_delta(f"{ic} LTspice ({vos})", d, ww, f"delta_hist_{ic}.png")

    # netlists + logs of every Phase 3 run (incl. aborted .step runs and subset fallbacks)
    for d in sorted(p for p in RUNS3.iterdir() if p.is_dir()):
        nd = pc.OUT / "netlists" / d.name
        nd.mkdir(parents=True, exist_ok=True)
        for f in [*d.glob("*.cir"), *d.glob("*.log"), *d.glob("*.json"), *d.glob("timing.csv"),
                  *d.glob("wall.txt")]:
            shutil.copy2(f, nd / f.name)
    write_summary(R, R2, source, stepA, ops, rows_pix, R2c, R3c)
    keep = ("agree_case4", "agree_0s", "class_undefined", "margin_min", "margin_p", "margin_lt",
            "headroom_min", "headroom_by_stage", "lower_sat", "comp_absmax", "vicm", "iout",
            "supply", "ok", "n_ok", "n_sim", "samples_ok", "vs_py", "vs_x0", "pix_allhigh")
    (pc.OUT / "run_state_phase3.json").write_text(json.dumps(
        {f"{k[0]}_{k[1]}_{k[2]}": {kk: r.get(kk) for kk in keep} | {"source": source[k]}
         for k, r in R.items()}, indent=1, default=float))
    print((pc.OUT / "summary_phase3.md").read_text())


def md(header, rows):
    return p2a.md_table(header, rows)


def ma(x):
    return f"{x * 1e3:.3g} mA"


def write_summary(R, R2, source, stepA, ops, rows_pix, R2c=None, R3c=None):
    pf = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    s = "# Phase 3 結果サマリー:抵抗10倍版と高抵抗の開放\n\n"
    s += ("- 基準回路:ケース4(E 系列丸め版、修正済み、+5/−1 V)の全抵抗を10倍にしたもの。"
          "Rf は `.param R=10k` で10倍にし、ideal-diode の負荷抵抗 R1(10k)は変更していない。"
          "電源、IC のパラメータ(`results/phase2/spec_table.md`)、1N4007 の条件は Phase 2 と同じ。\n"
          "- 開放:部品単体の値(10倍後)が閾値以上の経路を、回路から削除した"
          "(直列の2本はまとめて削除)。X1 は 1 MΩ、X2 は 500 kΩ、X3 は 300 kΩ が閾値。\n"
          "- 集計:4153 の一意パターン × 件数(全 14,780 件相当)。分類の基準はケース4の予測。"
          "CLASS 出力が 2.0 V 以上なら 1、0.8 V 以下なら 0、その間は未確定(不一致として数える)。\n"
          "- LTspice の実行:4 並列、24 チャンク。収束しない構成には Phase 2 と同じ代替手段を適用した"
          "(1000 パターンの部分集合、1パターンずつ `.op`、gmin=1e-10、1 ジョブ 20 秒で打ち切り)。"
          "この場合の値は、収束したパターンだけの集計になる。\n"
          "- NJU7032 は、全条件で `.op` + `.step` が収束しなかった。代替手段の部分集合は、途中から"
          "1000 パターンを 100 パターン(上位 50 + 無作為 50。1000 パターンの部分集合)に減らした。"
          "条件間で比較できるように、NJU7032 の集計はすべて共通の 100 パターンに限定している"
          "(Phase 2 の ×1 も同じ 100 パターンで比較)。\n\n")

    # BOM diff
    s += "## 部品表の差分(10倍後)\n\n"
    rows = []
    for cond in pc.CONDS:
        c = stepA["conditions"][cond]
        b = c["bom"]
        rows.append((cond, ", ".join(c["opened_paths"]) or "なし", len(c["opened_paths"]),
                     b["n_opened_parts"], b["n_mounted"], b["n_weight_resistors"],
                     f"{b['max_mounted_ohm'] / 1e3:g} kΩ({b['max_mounted_ref']})"))
    s += md(["条件", "開放する経路", "経路数", "開放する部品数", "実装する部品数(Rf、R1 を含む)",
             "うち重み抵抗", "残る最大の抵抗"], rows)

    # subset coverage
    subs = [(k, r) for k, r in R.items() if source[k] == "subset"]
    if subs:
        s += "\n## 代替手段(1パターンずつ `.op`)の網羅率\n\n"
        rows = []
        for (cfg, cond, vos), r in subs:
            si = r.get("subset_info", {})
            rows.append((cfg, cond, vos, f"{si.get('converged_all')} / {si.get('attempted_all')}",
                         f"{r['n_ok']} / {r['n_sim']}", r["samples_ok"]))
        s += md(["構成", "条件", "Vos", "収束(実行した部分集合全体)", "収束(共通 100 パターン)",
                 "集計した件数"], rows)

    # viewpoint 1
    s += "\n## 観点1:開放の影響(X1〜X3 と X0 の比較)\n\n### Python の理想計算\n\n"
    rows = []
    for cond in pc.CONDS:
        m = stepA["conditions"][cond]["metrics"]
        ch = m["changes"]
        rows.append((cond, f"{ch[0]}({ch[1]} / {ch[2]} / {ch[3]})", f"{m['label_acc']:.2%}",
                     m["ties"], f"{m['p1']:.3f} / {m['p5']:.3f}", f"{m['lt03']:.2%}",
                     f"{m['comp_max']:.3f}", f"{m['max_dmargin_mV']:.0f}"))
    s += md(["条件", "ケース4からの変化(反転 / 新たなタイ / タイ解消)", "ラベル正解率", "タイ",
             "マージン p1 / p5 [V]", "0.3 V 未満", "コンパレータ入力の最大 [V]",
             "最大 |Δ| [mV]"], rows)
    s += "\n### LTspice(同じ IC・同じ Vos の X0 に対する変化)\n\n"
    rows = []
    for (cfg, cond, vos), r in R.items():
        v = r.get("vs_x0")
        if not v:
            continue
        rows.append((cfg, cond, vos, f"{v['changed']}({v['flip']} / {v['new_tie']} / "
                     f"{v['un_tie']})", v["n_samples"], f"{v['max_dmargin_mV']:.0f}",
                     " / ".join(f"{v['post_max_abs_mV'][k]:.0f}" for k in KEYS)))
    s += md(["構成", "条件", "Vos", "予測の変化(反転 / 新たな未確定 / 未確定の解消)",
             "比較した件数", "最大 |Δマージン| [mV]", "ReLU 後の最大誤差 h0/h1/o0/o1 [mV]"], rows)

    # viewpoint 2
    s += "\n## 観点2:IC の非理想性の影響(LTspice と、同じ条件の Python 理想計算の比較)\n\n"
    rows = []
    for (cfg, cond, vos), r in R.items():
        d = {(e["neuron"], e["stage"]): e["max_abs_V"] for e in r["err_rows"]}
        v = r["vs_py"]
        rows.append((cfg, cond, vos, source[(cfg, cond, vos)],
                     f"{v['changed']}({v['flip']} / {v['new_tie']} / {v['un_tie']})",
                     " / ".join(f"{d[(k, 'post')] * 1e3:.0f}" for k in KEYS)))
    s += md(["構成", "条件", "Vos", "実行", "予測の差(反転 / 新たな未確定 / 未確定の解消)",
             "ReLU 後の最大誤差 h0/h1/o0/o1 [mV]"], rows)

    # viewpoint 3
    s += "\n## 観点3:10倍化の影響(X0 と Phase 2 の ×1 の比較)\n\n"
    rows = []
    for ic in ICS:
        for vos in VOS:
            a, b = R2.get((ic, vos)), R.get((ic, "X0", vos))
            pairs = [("×1(Phase 2)", a), ("×10(X0)", b)]
            if R2c and (ic, vos) in R2c:
                pairs += [("×1(両方で収束した共通部分)", R2c[(ic, vos)]),
                          ("×10(両方で収束した共通部分)", R3c[(ic, vos)])]
            for lab, r in pairs:
                if r is None:
                    rows.append((ic, vos, lab) + ("—",) * 8)
                    continue
                cov = "全件" if r["n_ok"] == 4153 else f"{r['n_ok']} パターン"
                rows.append((ic, vos, lab, cov, f"{r['agree_case4']:.2%}",
                             f"{r['margin_p'][1]:.3f} / {r['margin_p'][2]:.3f}",
                             f"{r['margin_lt']:.2%}",
                             " / ".join(str(r["iout"][st]["n_ilimit"]) for st in p2a.STAGES[:3]),
                             ma(r["supply"]["D1_clamp_sum"][1]),
                             ma(r["supply"]["I(V-)"][1] + 12 * r["supply"]["Iq_typ"]),
                             f"{max(r['per'][k]['post'].max() for k in ('o0', 'o1')):.2f} V"))
    s += md(["IC", "Vos", "抵抗", "収束", "ケース4 との一致率", "マージン p5 / p50 [V]",
             "0.3 V 未満", "ilimit 到達(件)add-sum / diode / follower",
             "D1 クランプ電流の最大(4個の合計)", "V− 電流の最大(Iq typ を含む)",
             "コンパレータ入力の最大"], rows)

    # judgement
    s += "\n## 判定表(Phase 2 §6 と同じ基準)\n\n"
    rows = []
    for (cfg, cond, vos), r in R.items():
        ok = r["ok"]
        cab = ("—" if r["comp_absmax"] is None else
               f"{r['comp_absmax']['max_in']:.2f} / {r['comp_absmax']['limit_hi']:.1f} V "
               f"{pf(ok['comp_absmax'])}")
        cov = "" if r["n_ok"] == 4153 else f"(収束 {r['n_ok']}/{r['n_sim']}、{r['samples_ok']} 件)"
        rows.append((f"{cfg} {cond} {vos}{cov}", f"{r['agree_case4']:.2%} {pf(ok['agree'])}",
                     f"{r['agree_0s']:.2%}", r["class_undefined"],
                     f"{r['margin_min'] * 1e3:.1f} mV {pf(ok['margin'])}",
                     " / ".join(f"{x:.3f}" for x in r["margin_p"]), f"{r['margin_lt']:.2%}",
                     f"{r['headroom_min']:.3f} V {pf(ok['headroom'])}", cab,
                     "PASS" if all(ok.values()) else "FAIL"))
    s += md(["構成", "ケース4 との一致率", "0s との一致率", "CLASS 未確定(件)", "最小マージン",
             "マージン p1/p5/p50 [V]", "0.3 V 未満", "上側レール余裕", "コンパレータ入力 / 絶対最大定格",
             "総合"], rows)

    s += "\n### 出力電流、入力同相範囲の違反、電源電流\n\n"
    rows = []
    for (cfg, cond, vos), r in R.items():
        sp = r["supply"]
        vic = ("—" if r["vicm"]["add-sum"] is None else
               " / ".join(str(r["vicm"][st]["n_viol"]) for st in p2a.STAGES))
        rows.append((f"{cfg} {cond} {vos}",
                     " / ".join(f"{ma(r['iout'][st]['max_abs_A'])}({r['iout'][st]['n_ilimit']})"
                                for st in p2a.STAGES[:3]), vic,
                     f"{ma(sp['I(V+)'][1] + sp['n_main'] * sp['Iq_typ'])}",
                     f"{ma(sp['I(V-)'][1] + sp['n_main'] * sp['Iq_typ'])}",
                     f"{ma(sp['D1_clamp_sum'][1])}",
                     f"{ma(sp['I(VCC)'][1] + sp['Iq_typ'])}"))
    s += md(["構成", "出力電流の最大(ilimit 到達件数)add-sum / diode / follower",
             "入力同相範囲の違反 add-sum / diode / follower / comparator", "V+ 最大", "V− 最大",
             "D1 クランプ最大", "VCC 最大"], rows)
    s += ("\n電源電流には、静止電流 Iq(typ)× ch 数を加算した(V+ と V− は 12 ch、VCC は 1 ch)。"
          "max 値での合計は `supply_current_phase3.csv` を参照。\n")

    s += "\n## 画素入力の電流(Pico の GPIO で駆動するときの参考)\n\n"
    rows = [(p["config"], p["cond"], p["vos"], f"{p['max_per_pixel_uA']:.1f}", p["max_pixel"],
             "—" if p["allhigh_total_uA"] is None else f"{p['allhigh_total_uA']:.1f}")
            for p in rows_pix]
    s += md(["構成", "条件", "Vos", "1本あたりの最大 [µA]", "最大の画素",
             "全画素 High のときの合計 [µA]"], rows)

    s += "\n## 層ごとの誤差\n\n`layer_error_phase3.csv`(同じ条件の Python 理想計算に対する誤差)と、" \
         "`layer_error_phase3_vs_X0.csv`(LTspice の X0 に対する誤差)を参照。" \
         "Python どうしの比較(X1〜X3 と X0)は `layer_error_python_vs_X0.csv`。\n"

    f = pc.P3 / "config" / "phase3_findings.md"
    s += "\n## 所見と推奨する開放閾値\n\n" + (f.read_text(encoding="utf-8") if f.exists()
                                             else "(未記入)\n")
    s += ("\n## 図と出力物\n\n- `figures/margin_hist_<IC>.png`、`figures/layer_scatter_vs_X0_<IC>.png`、"
          "`figures/delta_hist_<python|IC>.png`\n- `python_ideal_X*.csv`、`per_pattern_<IC>_<X*>_<vos>.csv`、"
          "`bom_X*.csv`\n- `layer_error_phase3.csv`、`supply_current_phase3.csv`、`pixel_current.csv`\n"
          "- `netlists/`、実行スクリプト `phase3/src/`\n")
    (pc.OUT / "summary_phase3.md").write_text(s, encoding="utf-8")


if __name__ == "__main__":
    main()
