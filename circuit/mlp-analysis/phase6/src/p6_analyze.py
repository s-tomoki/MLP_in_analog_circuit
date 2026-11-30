"""Phase 6 Step 3: MCP6002 (M02u) over all 4153 patterns, edge cases and distributions.

Loads V1_vos0, M02u_{vosp,vos0,vosn} (+ any <run>_fill_<chunk> gap-fill runs), compares with the
Python reference (X2, [-0.5, 5] V) and with the per-pattern features of Step 1 (edge_cases.csv).
Classification from d = V(L1_P1) - V(L1_P0): 1 / 0, 'unstable' if |d| < 10 mV (as Phase 5).
"""

import csv
import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import p6_common as p6  # noqa: E402,I001  (sets sys.path)
import p5_common as p5  # noqa: E402
import p3_common as pc  # noqa: E402
import p2_load  # noqa: E402
import p2_raw  # noqa: E402

KEYS = ("h0", "h1", "o0", "o1")
VPOS, VNEG = p5.VPOS, p5.VNEG
FIG = p6.OUT / "figures"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK2, GRID, SURFACE = "#52514e", "#dddcd6", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})
CONFIGS = [("V1", "vos0"), ("M02u", "vosp"), ("M02u", "vos0"), ("M02u", "vosn")]
MCP_IN_ABSMAX = (VNEG - 1.0, VPOS + 1.0)
N = 4153


def chunk_ok(run_dir, name):
    log = run_dir / f"{name}.log"
    if not log.exists():
        return False
    t = log.read_text(errors="ignore")
    return "Total elapsed time" in t and "Simulation Failed" not in t


p2_load.chunk_ok = chunk_ok


def load(cfg, vos):
    """Main run + gap-fill runs merged into one data dict (NaN where not converged)."""
    run = f"{cfg}_{vos}"
    p2_load.RUNS = p6.RUNS6
    data, st, oa, info, man = p2_load.load_run(run, N, allow_missing=True)
    fills = sorted(p.name for p in p6.RUNS6.glob(f"{run}_fill_*") if (p / "wall.txt").exists())
    for fr in fills:
        d2, *_ = p2_load.load_run(fr, N, allow_missing=True)
        ok = ~np.isnan(d2["v(l1_p0_rnd)"])
        for k, v in d2.items():
            if k in data:
                data[k][ok] = v[ok]
    ids = np.flatnonzero(~np.isnan(data["v(l1_p0_rnd)"]))
    return {"cfg": cfg, "vos": vos, "run": run, "fills": fills, "data": data, "st": st, "oa": oa,
            "ids": ids}


def V(r, net):
    return r["data"][f"v({net.lower()})"]


def classify(d):
    return np.where(np.abs(d) < p5.UNSTABLE_MV * 1e-3, -2, np.where(d > 0, 1, 0))


def derive(r):
    st, oa = r["st"], r["oa"]
    per = {k: {"pre": V(r, s["addsum_out"]), "post": V(r, s["follower_out"]),
               "dop": V(r, s["diode_opout"])} for k, s in st.items()}
    r["per"] = per
    r["d"] = per["o1"]["post"] - per["o0"]["post"]
    r["cls"] = classify(r["d"])
    r["vid"] = {k: V(r, oa[s["addsum"]]["inn"]) - V(r, oa[s["addsum"]]["inp"]) for k, s in st.items()}
    tops = np.max([np.maximum.reduce([per[k]["pre"], per[k]["dop"], per[k]["post"]]) for k in KEYS], 0)
    r["headroom"] = VPOS - tops
    r["l1max"] = np.maximum(per["o0"]["post"], per["o1"]["post"])
    ins = [V(r, oa[s[x]][pin]) for s in st.values() for x in ("addsum", "diode", "follower")
           for pin in ("inp", "inn")]
    r["in_min"], r["in_max"] = np.min(ins, 0), np.max(ins, 0)
    r["ivm"] = r["data"]["i(v-)"]


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    ref = np.load(p5.OUT / "python_ref_X2_vm0p5.npz")
    P = np.load(pc.P1 / "patterns.npz")
    pats, w = P["patterns"], P["counts"].astype(float)
    c4 = np.load(pc.P1 / "case_results.npz")["4__pred"]
    feat = list(csv.DictReader(open(p6.OUT / "edge_cases.csv")))
    F = {k: np.array([float(x[k]) for x in feat]) for k in feat[0] if k != "core100_group"}
    lab = P["label_counts"]
    R = {}
    for cfg, vos in CONFIGS:
        if (p6.RUNS6 / f"{cfg}_{vos}" / "wall.txt").exists():
            R[(cfg, vos)] = load(cfg, vos)
            derive(R[(cfg, vos)])
    c_py = classify(ref["margin"])
    tie_py = ref["pred"] == -1
    rep = {"configs": {}}

    # ---- per-config overall table
    for k, r in R.items():
        ids = r["ids"]
        m = np.zeros(N, bool)
        m[ids] = True
        cls = r["cls"]
        stable = m & (cls != -2) & (c_py != -2) & ~tie_py
        mism = stable & (cls != c_py)
        ok4 = m & (cls == c4) & (c4 != -1)
        correct = np.where(cls == 1, lab[:, 1], np.where(cls == 0, lab[:, 0], 0))
        post_err = {n_: np.abs(r["per"][n_]["post"] - ref[f"{n_}_post"]) for n_ in KEYS}
        rep["configs"][f"{k[0]}_{k[1]}"] = {
            "converged_patterns": int(m.sum()), "converged_samples": int(w[m].sum()),
            "fills": r["fills"],
            "mismatch_vs_py": {"patterns": int(mism.sum()), "samples": int(w[mism].sum())},
            "unstable": {"patterns": int((m & (cls == -2)).sum()), "samples": int(w[m & (cls == -2)].sum())},
            "agree_case4_weighted": float(w[ok4].sum() / w[m].sum()),
            "label_accuracy": float(correct[m].sum() / w[m].sum()),
            "post_err_max_mV": {n_: float(np.nanmax(post_err[n_][ids]) * 1e3) for n_ in KEYS},
            "min_abs_d_V": float(np.abs(r["d"][ids]).min()),
            "headroom_min_V": float(np.nanmin(r["headroom"][ids])),
            "l1max_V": float(np.nanmax(r["l1max"][ids])),
            "vid_max_V": {n_: float(np.nanmax(np.abs(r["vid"][n_][ids]))) for n_ in KEYS},
            "in_range_V": [float(np.nanmin(r["in_min"][ids])), float(np.nanmax(r["in_max"][ids]))],
            "ivm_max_mA_incl_iq": float(np.nanmax(r["ivm"][ids]) * 1e3
                                        + (12 * 0.1 if k[0] == "M02u" else 0)),
        }
        r["mism"], r["post_err"] = mism, post_err

    # ---- validation
    val = {}
    if ("V1", "vos0") in R:
        c = rep["configs"]["V1_vos0"]
        val["V1_full"] = {"post_err_max_mV": max(c["post_err_max_mV"].values()),
                          "mismatch": c["mismatch_vs_py"]["patterns"],
                          "pass": max(c["post_err_max_mV"].values()) <= 5
                          and c["mismatch_vs_py"]["patterns"] == 0}
    for vos in ("vosp", "vosn"):
        if ("M02u", vos) not in R:
            continue
        p2_load.RUNS = p5.RUNS5
        d5, st5, *_ = p2_load.load_run(f"M02u_{vos}", N, allow_missing=True)
        ids5 = np.flatnonzero(~np.isnan(d5["v(l1_p0_rnd)"]))
        r = R[("M02u", vos)]
        diff = max(float(np.nanmax(np.abs(d5[f"v({st5[n_]['follower_out'].lower()})"][ids5]
                                          - r["per"][n_]["post"][ids5]))) for n_ in KEYS)
        val[f"repro_phase5_M02u_{vos}"] = {"patterns": len(ids5), "max_post_diff_mV": diff * 1e3,
                                           "pass": diff * 1e3 <= 0.1}
    rep["validation"] = val

    # ---- Vos flips (classification differs across the three M02u conditions)
    mv = [R[("M02u", v)] for v in ("vosp", "vos0", "vosn") if ("M02u", v) in R]
    if len(mv) == 3:
        common_m = np.ones(N, bool)
        for r in mv:
            mm = np.zeros(N, bool)
            mm[r["ids"]] = True
            common_m &= mm
        cl = np.array([r["cls"] for r in mv])
        vos_flip = common_m & ~np.all(cl == cl[0], axis=0)
    else:
        vos_flip = np.zeros(N, bool)
    F["vos_flip"] = vos_flip.astype(float)

    # ---- category table
    ink = F["ink"]
    cats = [
        ("全体", np.ones(N, bool)),
        ("白紙(点灯 0)", F["blank"] == 1),
        ("点灯 1〜3", (ink >= 1) & (ink <= 3)),
        ("点灯 4〜6", (ink >= 4) & (ink <= 6)),
        ("点灯 7〜10", (ink >= 7) & (ink <= 10)),
        ("点灯 11〜14", (ink >= 11) & (ink <= 14)),
        ("点灯 15 以上", ink >= 15),
        ("ラベルが混在", F["mixed_label"] == 1),
        ("出現 1 回", F["count"] == 1),
        ("他クラスまでハミング距離 1", F["hamming_to_other_class"] == 1),
        ("同 2", F["hamming_to_other_class"] == 2),
        ("Python でタイ", F["tie_py"] == 1),
        ("|d_py| < 10 mV", F["d_lt_10mV"] == 1),
        ("|d_py| < 50 mV", F["d_lt_50mV"] == 1),
        ("ReLU の境界(|pre| < 50 mV)", F["relu_edge_50mV"] == 1),
        ("Vos の符号で判定が変わる(M02u)", vos_flip),
        ("多数派ラベル 0", F["majority_label"] == 0),
        ("多数派ラベル 1", F["majority_label"] == 1),
        ("test にだけ出現", (F["n_train"] == 0)),
    ]
    cat_rows = []
    for name, msk in cats:
        row = {"区分": name, "パターン": int(msk.sum()), "件数": int(w[msk].sum()),
               "件数の割合": f"{100 * w[msk].sum() / w.sum():.2f}%"}
        for (cfg, vos), r in R.items():
            if cfg != "M02u":
                continue
            mm = np.zeros(N, bool)
            mm[r["ids"]] = True
            s_ = msk & mm
            row[f"{vos}:不一致(件)"] = int(w[s_ & r["mism"]].sum())
            row[f"{vos}:不安定(件)"] = int(w[s_ & (r["cls"] == -2)].sum())
            if s_.any():
                row[f"{vos}:ReLU後誤差max[mV]"] = f"{max(np.nanmax(r['post_err'][n_][s_]) for n_ in KEYS) * 1e3:.1f}"
                row[f"{vos}:VIDmax[V]"] = f"{max(np.nanmax(np.abs(r['vid'][n_][s_])) for n_ in KEYS):.2f}"
                row[f"{vos}:L1max[V]"] = f"{np.nanmax(r['l1max'][s_]):.2f}"
                row[f"{vos}:余裕min[V]"] = f"{np.nanmin(r['headroom'][s_]):.2f}"
        cat_rows.append(row)
    rep["categories"] = cat_rows

    # ---- activation / saturation codes
    code_rows = []
    names = lambda c: "+".join(k for i, k in enumerate(KEYS) if (int(c) >> i) & 1) or "なし"  # noqa: E731
    for c in np.unique(F["act_code"]):
        msk = F["act_code"] == c
        code_rows.append((f"{int(c)}", names(c), int(msk.sum()), int(w[msk].sum()),
                          int(w[msk & tie_py].sum())))
    sat_rows = []
    for c in np.unique(F["sat_code"]):
        msk = F["sat_code"] == c
        vmax = max((np.nanmax(np.abs(R[("M02u", "vosp")]["vid"][n_][msk])) for n_ in KEYS)) \
            if ("M02u", "vosp") in R else float("nan")
        sat_rows.append((f"{int(c)}", names(c), int(msk.sum()), int(w[msk].sum()), f"{vmax:.2f}"))

    # ---- largest-error patterns (M02u), cause classification
    err_rows = []
    for vos in ("vosp", "vosn"):
        r = R.get(("M02u", vos))
        if r is None:
            continue
        for n_ in KEYS:
            e = np.nan_to_num(r["post_err"][n_], nan=-1)
            for p in np.argsort(-e)[:5]:
                pre_py = ref[f"{n_}_pre"][p]
                cause = ("ReLU 境界の越え(Python は 0、LTspice は正)" if pre_py <= 0 and r["per"][n_]["post"][p] > 1e-3
                         else "線形領域での Vos の集積")
                err_rows.append((vos, n_, int(p), int(w[p]), int(ink[p]), f"{pre_py:+.3f}",
                                 f"{ref[f'{n_}_post'][p]:.3f}", f"{r['per'][n_]['post'][p]:.3f}",
                                 f"{e[p] * 1e3:.1f}", cause))
    # error vs Python post value (linear gain of Vos)
    gain_rows = []
    for vos in ("vosp", "vosn"):
        r = R.get(("M02u", vos))
        if r is None:
            continue
        for n_ in KEYS:
            lin = (ref[f"{n_}_pre"] > 0.1)
            lin_ids = np.intersect1d(np.flatnonzero(lin), r["ids"])
            e = r["per"][n_]["post"][lin_ids] - ref[f"{n_}_post"][lin_ids]
            gain_rows.append((vos, n_, len(lin_ids), f"{np.mean(e) * 1e3:+.1f}", f"{np.std(e) * 1e3:.1f}",
                              f"{np.max(np.abs(e)) * 1e3:.1f}"))

    # ---- label / split distribution
    ls_rows = []
    for (cfg, vos), r in R.items():
        mm = np.zeros(N, bool)
        mm[r["ids"]] = True
        cls = r["cls"]
        for li in (0, 1):
            tot = lab[mm, li].sum()
            cor = lab[mm & (cls == li), li].sum()
            ls_rows.append((f"{cfg} {vos}", f"ラベル {li}", int(tot), f"{cor / tot:.2%}"))
        for si, sn in ((0, "train"), (1, "test")):
            spl = P["split_counts"][:, si]
            corr = np.where(cls == 1, lab[:, 1], np.where(cls == 0, lab[:, 0], 0)) / np.maximum(w, 1)
            tot = spl[mm].sum()
            ls_rows.append((f"{cfg} {vos}", sn, int(tot), f"{(corr[mm] * spl[mm]).sum() / tot:.2%}"))

    per_pattern_csv(R, ref, F, w)
    figures(R, ref, F, pats, w, vos_flip, lab)
    write_summary(rep, cat_rows, code_rows, sat_rows, err_rows, gain_rows, ls_rows)
    (p6.OUT / "step3_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=float))
    for d in sorted(p for p in p6.RUNS6.iterdir() if p.is_dir()):
        nd = p6.OUT / "netlists" / d.name
        nd.mkdir(parents=True, exist_ok=True)
        for f in [*d.glob("*.cir"), *d.glob("*.log"), *d.glob("*.json"), *d.glob("timing.csv"),
                  *d.glob("wall.txt")]:
            shutil.copy2(f, nd / f.name)
    print((p6.OUT / "summary_phase6.md").read_text())


def per_pattern_csv(R, ref, F, w):
    for (cfg, vos), r in R.items():
        with open(p6.OUT / f"per_pattern_{cfg}_{vos}.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["pattern_id", "count", "class(-2=unstable)", "d_V", "d_py_V"]
                        + [f"post_{k}_V" for k in KEYS] + [f"err_{k}_mV" for k in KEYS]
                        + [f"vid_{k}_V" for k in KEYS] + ["headroom_V", "l1max_V", "i_vminus_A"])
            for p in r["ids"]:
                wr.writerow([p, int(w[p]), int(r["cls"][p]), f"{r['d'][p]:.6g}", f"{ref['margin'][p]:.6g}"]
                            + [f"{r['per'][k]['post'][p]:.6g}" for k in KEYS]
                            + [f"{(r['per'][k]['post'][p] - ref[f'{k}_post'][p]) * 1e3:.4g}" for k in KEYS]
                            + [f"{r['vid'][k][p]:.4g}" for k in KEYS]
                            + [f"{r['headroom'][p]:.4g}", f"{r['l1max'][p]:.4g}", f"{r['ivm'][p]:.4g}"])


def img(ax, pat):
    import dataset
    im = np.full(49, np.nan)
    im[dataset.ACTIVE_IDX] = pat
    cmap = matplotlib.colormaps["Greys"].copy()
    cmap.set_bad("#efeee9")
    ax.imshow(im.reshape(7, 7), cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def figures(R, ref, F, pats, w, vos_flip, lab):
    # ink vs d (Python) coloured by majority label, M02u mismatches marked
    fig, ax = plt.subplots(figsize=(7, 4.5))
    jit = (np.random.default_rng(0).random(N) - 0.5) * 0.4
    for li, col in ((0, C1), (1, C2)):
        m = F["majority_label"] == li
        ax.scatter(F["ink"][m] + jit[m], ref["margin"][m], s=np.clip(w[m], 3, 60), color=col, alpha=0.5,
                   linewidths=0, label=f"majority label {li}")
    for vos, mk in (("vosp", "^"), ("vosn", "v")):
        r = R.get(("M02u", vos))
        if r is not None and r["mism"].any():
            m = r["mism"]
            ax.scatter(F["ink"][m] + jit[m], ref["margin"][m], marker=mk, s=40, facecolors="none",
                       edgecolors=INK2, label=f"M02u {vos}: mismatch vs Python")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xlabel("lit pixels (of 24 wired)")
    ax.set_ylabel("d = V(L1_P1) − V(L1_P0), Python [V]")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Decision variable vs ink (marker area ∝ sample count)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "ink_vs_d.png", dpi=130)
    plt.close(fig)
    # activation code histogram
    codes = np.unique(F["act_code"])
    names = ["+".join(k for i, k in enumerate(KEYS) if (int(c) >> i) & 1) or "none" for c in codes]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(range(len(codes)), [w[F["act_code"] == c].sum() for c in codes], color=C1)
    ax.set_xticks(range(len(codes)), names, fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("samples (log)")
    ax.set_title("Which add-sums are positive (Python, X2)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "activation_codes.png", dpi=130)
    plt.close(fig)
    # d histogram for the three Vos
    fig, axs = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
    for ax, vos in zip(axs, ("vosp", "vos0", "vosn")):
        r = R.get(("M02u", vos))
        if r is None:
            ax.axis("off")
            continue
        ax.hist(r["d"][r["ids"]], bins=np.linspace(-4, 4, 81), weights=w[r["ids"]], color=C1,
                edgecolor=SURFACE, linewidth=0.4)
        ax.set_yscale("log")
        ax.set_title(f"M02u {vos}", fontsize=9)
        ax.set_xlabel("d [V]")
    axs[0].set_ylabel("samples (log)")
    fig.tight_layout()
    fig.savefig(FIG / "d_hist_vos.png", dpi=130)
    plt.close(fig)
    # error distribution
    fig, axs = plt.subplots(1, 4, figsize=(13, 3), sharey=True)
    for ax, n_ in zip(axs, KEYS):
        for vos, col in (("vosp", C2), ("vos0", INK2), ("vosn", C1)):
            r = R.get(("M02u", vos))
            if r is None:
                continue
            e = (r["per"][n_]["post"] - ref[f"{n_}_post"])[r["ids"]] * 1e3
            ax.hist(e, bins=np.linspace(-40, 40, 81), weights=w[r["ids"]], histtype="step", color=col,
                    label=vos)
        ax.set_title(f"{n_}: LTspice − Python (ReLU out)", fontsize=9)
        ax.set_xlabel("[mV]")
        ax.set_yscale("log")
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "error_hist.png", dpi=130)
    plt.close(fig)
    # edge-case gallery
    r = R.get(("M02u", "vosp"))
    groups = [("Vos flip", np.flatnonzero(vos_flip)),
              ("Python tie", np.flatnonzero(F["tie_py"] == 1)),
              ("mixed label (most samples)", np.argsort(-(F["mixed_label"] * w))[:5]),
              ("Hamming 1 to other class", np.flatnonzero(F["hamming_to_other_class"] == 1)),
              ("max VID (M02u vosp)", np.argsort(-np.nan_to_num(np.max([np.abs(r["vid"][n_]) for n_ in KEYS], 0)))[:5]
               if r is not None else []),
              ("max L1 (M02u vosp)", np.argsort(-np.nan_to_num(r["l1max"]))[:5] if r is not None else [])]
    fig, axs = plt.subplots(len(groups), 5, figsize=(9, 2.0 * len(groups)))
    for gi, (gname, idx) in enumerate(groups):
        idx = list(idx)[:5]
        for j in range(5):
            ax = axs[gi, j]
            if j >= len(idx):
                ax.axis("off")
                continue
            p = idx[j]
            img(ax, pats[p])
            ax.set_title(f"#{p} n={int(w[p])} L0:{lab[p, 0]} L1:{lab[p, 1]}\nd={ref['margin'][p] * 1e3:+.0f} mV",
                         fontsize=7)
        axs[gi, 0].set_ylabel(gname, fontsize=8)
    fig.suptitle("Edge-case patterns (black = 1, beige = not wired)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "edge_case_gallery.png", dpi=120)
    plt.close(fig)


def md(h, rows):
    s = "| " + " | ".join(h) + " |\n|" + "---|" * len(h) + "\n"
    return s + "".join("| " + " | ".join(str(c) for c in row) + " |\n" for row in rows)


def write_summary(rep, cat_rows, code_rows, sat_rows, err_rows, gain_rows, ls_rows):
    s = "# Phase 6 結果サマリー:MCP6002 の全パターン評価とエッジケース\n\n"
    s += ("- 回路:X2、D1 なし、×10、+5 / −0.5 V、コンパレータなし(d の符号で判定。|d| < 10 mV は判定不安定)。\n"
          "- オペアンプ:MCP6002 の UniversalOpAmp2(M02u)。Vos は +max(+4.5 mV)、0、−max の3条件。"
          "検証用に V1(理想に近い設定)も実行した。\n"
          "- 対象:全 4153 の一意パターン(14,780 件)。件数は、全 14,780 件のうちの数。\n"
          "- 分類の基準:同じ回路の Python 理想計算(X2、[−0.5, 5] V)との不一致の件数。"
          "判定不安定と Python のタイは除く。\n\n")
    s += "## 全体の判定\n\n"
    rows = []
    for k, c in rep["configs"].items():
        rows.append((k, f"{c['converged_patterns']}/4153" + (f"(補完 {len(c['fills'])})" if c["fills"] else ""),
                     f"{c['mismatch_vs_py']['patterns']} / {c['mismatch_vs_py']['samples']}",
                     f"{c['unstable']['patterns']} / {c['unstable']['samples']}",
                     f"{c['agree_case4_weighted']:.2%}", f"{c['label_accuracy']:.2%}",
                     " / ".join(f"{c['post_err_max_mV'][n_]:.1f}" for n_ in KEYS),
                     f"{c['headroom_min_V']:.2f}", f"{c['l1max_V']:.2f}",
                     " / ".join(f"{c['vid_max_V'][n_]:.2f}" for n_ in KEYS),
                     f"{c['in_range_V'][0]:.3f} 〜 {c['in_range_V'][1]:.3f}", f"{c['ivm_max_mA_incl_iq']:.2f}"))
    s += md(["構成", "収束", "Python との不一致(パターン / 件)", "判定不安定(パターン / 件)",
             "ケース4 との一致(件数)", "ラベル正解率", "ReLU 後の最大誤差 h0/h1/o0/o1 [mV]",
             "上側レール余裕の最小 [V]", "L1 の最大 [V]", "add-sum の最大 |VID| h0/h1/o0/o1 [V]",
             "全オペアンプ入力の範囲 [V](定格 −1.5〜6.0)", "V− 電流の最大 [mA](Iq 込み)"], rows)
    s += "\n**検証:** " + "、".join(f"{k}:{'PASS' if v['pass'] else 'FAIL'}({', '.join(f'{kk}={vv:.3g}' if isinstance(vv, float) else f'{kk}={vv}' for kk, vv in v.items() if kk != 'pass')})"
                                     for k, v in rep["validation"].items()) + "\n"

    s += "\n## エッジケースの区分ごとの集計(M02u)\n\n"
    hdr = list(cat_rows[0].keys())
    s += md(hdr, [[row.get(h, "") for h in hdr] for row in cat_rows])
    s += ("\n不一致と不安定の列は件数(全 14,780 件中)。誤差、VID、L1、余裕の列は、その区分内の最悪値。\n")

    s += "\n## 活性化の組み合わせ(Python、正の add-sum)\n\n"
    s += md(["コード", "正のニューロン", "パターン", "件数", "うちタイ(件)"], code_rows)
    s += "\n## 下側で飽和する add-sum の組み合わせ\n\n"
    s += md(["コード", "飽和するニューロン", "パターン", "件数", "最大 |VID| [V](M02u vosp)"], sat_rows)

    s += "\n## 誤差の大きい入力(M02u、ニューロンごとの上位 5)\n\n"
    s += md(["Vos", "ニューロン", "パターン", "件数", "点灯", "Python の pre [V]", "Python の ReLU 後 [V]",
             "LTspice の ReLU 後 [V]", "誤差 [mV]", "分類"], err_rows)
    s += "\n### 線形領域(Python の pre > 0.1 V)での誤差の統計(Vos の集積)\n\n"
    s += md(["Vos", "ニューロン", "パターン", "平均 [mV]", "標準偏差 [mV]", "最大 [mV]"], gain_rows)

    s += "\n## ラベル別・split 別の正解率(件数ベース)\n\n"
    s += md(["構成", "区分", "件数", "正解率"], ls_rows)

    f = p6.P6 / "config" / "phase6_findings.md"
    s += "\n## 所見\n\n" + (f.read_text(encoding="utf-8") if f.exists() else "(未記入)\n")
    s += ("\n## 出力物\n\n- `edge_cases.csv`(パターンごとの特徴量とフラグ)、`per_pattern_<config>_<vos>.csv`、"
          "`step1_features.json`、`step3_report.json`\n- 図:`figures/ink_vs_d.png`、`activation_codes.png`、"
          "`d_hist_vos.png`、`error_hist.png`、`edge_case_gallery.png`\n- `netlists/`、実行スクリプト `phase6/src/`\n")
    (p6.OUT / "summary_phase6.md").write_text(s, encoding="utf-8")


if __name__ == "__main__":
    main()
