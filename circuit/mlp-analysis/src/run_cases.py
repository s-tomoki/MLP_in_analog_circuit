"""Steps 3-6: build dataset, evaluate every case, compare layers, judge, plot, summarise."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import circuit_model  # noqa: E402
import dataset  # noqa: E402
import model_ref  # noqa: E402
import paths  # noqa: E402

OUT = paths.project("output_dir")
FIG = OUT / "figures"
KEYS = ("h0", "h1", "o0", "o1")  # hidden P0, P1, output P0, P1
MARGIN_MIN = 0.3
RAIL_HEADROOM = 0.3
COMP_IN_MAX = 3.0
AGREE_MIN = 0.75

# figure styling (dataviz reference palette, light mode)
C1, C2 = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#dddcd6", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})


def load_cfg():
    return json.loads((paths.PROJECT_ROOT / "config" / "cases.json").read_text())


def load_net(name):
    return json.loads((OUT / f"netlist_{name}.json").read_text())


# ---------------------------------------------------------------- evaluation
def eval_model(case, X, weights):
    f = model_ref.forward(X, weights)
    z = f["z"]
    r = {"h0_pre": f["h_pre"][:, 0], "h1_pre": f["h_pre"][:, 1],
         "h0_post": f["h"][:, 0], "h1_post": f["h"][:, 1],
         "o0_pre": z[:, 0], "o1_pre": z[:, 1]}
    if case["output"] == "softmax":
        p = model_ref.softmax(z)
        r.update(o0_post=p[:, 0], o1_post=p[:, 1], pred=model_ref.predict_softmax(z))
    else:
        o = np.maximum(z, 0.0)
        r.update(o0_post=o[:, 0], o1_post=o[:, 1], pred=model_ref.predict_relu(z))
    r["margin"] = r["o1_post"] - r["o0_post"]
    return r


def eval_circuit(case, X, net, defaults, input_map=None, impedance_scale=None):
    res = circuit_model.evaluate(
        net, X, case["rails"],
        impedance_scale=impedance_scale or case.get("impedance_scale", 1),
        vcc=defaults["vcc"], v_in_high=defaults["v_in_high"],
        input_map=input_map or case.get("input_map"))
    r = {}
    for key, name in zip(KEYS, circuit_model.neuron_names(net)):
        for fld in ("vp", "pre_raw", "pre", "post", "clip"):
            r[f"{key}_{fld}"] = res[name][fld]
    r["pred"] = res["_class"]
    r["margin"] = res["_margin"]
    return r


# ---------------------------------------------------------------- stats helpers
def wstats(err, w):
    m = np.average(err, weights=w)
    s = np.sqrt(np.average((err - m) ** 2, weights=w))
    return m, s, np.max(np.abs(err))


def wpercentile(v, w, qs):
    o = np.argsort(v)
    cw = np.cumsum(w[o]) / w.sum()
    return [v[o][np.searchsorted(cw, q / 100.0)] for q in qs]


def wlinfit(x, y, w):
    a, b = np.polyfit(x, y, 1, w=np.sqrt(w))
    pred = a * x + b
    ybar = np.average(y, weights=w)
    r2 = 1 - np.sum(w * (y - pred) ** 2) / np.sum(w * (y - ybar) ** 2)
    return a, b, r2, np.max(np.abs(y - pred))


def agree(p, q, w):
    return float(np.sum(w * (p == q)) / w.sum())


# ---------------------------------------------------------------- figures
def fig_margin_hist(cid, desc, margin, w):
    am = np.abs(margin)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, hi in zip(axs, (am.max() * 1.02, 1.0)):
        bins = np.linspace(0, hi, 61)
        ax.hist(am, bins=bins, weights=w, color=C1, edgecolor=SURFACE, linewidth=0.5)
        ax.axvline(MARGIN_MIN, color=INK2, linestyle="--", linewidth=1)
        ax.text(MARGIN_MIN, ax.get_ylim()[1] * 0.95, f" {MARGIN_MIN} V", color=INK2,
                va="top", fontsize=8)
        ax.set_xlabel("|V(L1_P1) − V(L1_P0)| [V]")
        ax.set_ylabel("samples")
        ax.set_xlim(0, hi)
    axs[1].set_title("zoom 0–1 V", color=INK2, fontsize=9)
    n_lt = int(np.sum(w * (am < MARGIN_MIN)))
    title = desc.rstrip(".")
    fig.suptitle(f"Case {cid}: comparator margin ({title})  —  {n_lt} samples < {MARGIN_MIN} V",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / f"margin_hist_{cid}.png", dpi=130)
    plt.close(fig)


def fig_scatter(cid, ref, r):
    fig, axs = plt.subplots(2, 4, figsize=(12, 6))
    for j, key in enumerate(KEYS):
        clipped = r[f"{key}_clip"] != 0
        for i, stage in enumerate(("pre", "post")):
            ax = axs[i, j]
            x, y = ref[f"{key}_{stage}"], r[f"{key}_{stage}"]
            lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
            ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=0.8, zorder=1)
            ax.scatter(x[~clipped], y[~clipped], s=6, color=C1, label="not clipped", zorder=2,
                       linewidths=0)
            if clipped.any():
                ax.scatter(x[clipped], y[clipped], s=8, color=C2, label="clipped at rail",
                           zorder=3, linewidths=0)
            ax.set_title(f"{key} {stage}-activation", fontsize=9)
            ax.set_xlabel("case 1∞ [V]")
            ax.set_ylabel(f"case {cid} [V]")
    h, lab = axs[0, 0].get_legend_handles_labels()
    for ax in axs.flat:
        hh, ll = ax.get_legend_handles_labels()
        if len(ll) > len(lab):
            h, lab = hh, ll
    fig.legend(h, lab, loc="upper right", frameon=False, markerscale=2)
    fig.suptitle(f"Case {cid} vs case 1∞ (one dot per unique pattern; line = y = x)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.9, 0.96))
    fig.savefig(FIG / f"layer_scatter_{cid}.png", dpi=130)
    plt.close(fig)


def pattern_image(p24):
    img = np.full(49, np.nan)
    img[dataset.ACTIVE_IDX] = p24
    return img.reshape(7, 7)


def fig_low_margin(cid, pats, margin, pred, p0s, lab_counts, n=20):
    order = np.argsort(np.abs(margin))[:n]
    cmap = matplotlib.colormaps["Greys"].copy()
    cmap.set_bad("#efeee9")
    fig, axs = plt.subplots(4, 5, figsize=(10, 9))
    for ax, i in zip(axs.flat, order):
        ax.imshow(pattern_image(pats[i]), cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        c0, c1 = lab_counts[i]
        pr = "tie" if pred[i] == model_ref.TIE else str(pred[i])
        ax.set_title(f"|m|={abs(margin[i]) * 1e3:.0f} mV  pred={pr} (0s={p0s[i]})\n"
                     f"label 0:{c0}  1:{c1}", fontsize=8)
    fig.suptitle(f"Case {cid}: 20 unique patterns with the smallest comparator margin\n"
                 "(black = 1, white = 0, beige = pixel not wired)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / f"low_margin_{cid}.png", dpi=130)
    plt.close(fig)


def fig_tie_patterns(pats, idx, lab_counts, fname, title):
    if len(idx) == 0:
        return
    n = min(len(idx), 20)
    cols = 5
    rows = (n + cols - 1) // cols
    cmap = matplotlib.colormaps["Greys"].copy()
    cmap.set_bad("#efeee9")
    fig, axs = plt.subplots(rows, cols, figsize=(10, 2.3 * rows), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, i in zip(axs.flat, idx[:n]):
        ax.imshow(pattern_image(pats[i]), cmap=cmap, vmin=0, vmax=1)
        c0, c1 = lab_counts[i]
        ax.set_title(f"label 0:{c0}  1:{c1}", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- output
def write_per_sample(cid, r, ds, inv, pid_label):
    cols = [k for k in r if k not in ("pred", "margin")] + ["pred", "margin"]
    with open(OUT / f"per_sample_{cid}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["sample", "split", "src_index", "label", "pattern_id"] + cols)
        for s in range(len(inv)):
            u = inv[s]
            wr.writerow([s, ds["split"][s], ds["src_index"][s], ds["label"][s], u]
                        + [fmt(r[c][u]) for c in cols])


def fmt(v):
    if isinstance(v, (np.integer, int)):
        return int(v)
    return f"{float(v):.6g}"


def md_table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    for row in rows:
        s += "| " + " | ".join(str(c) for c in row) + " |\n"
    return s


def main():
    cfg = load_cfg()
    defaults = cfg["defaults"]
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)

    # Step 3: dataset
    ds = dataset.load_binary_01()
    pats, inv, cnt = dataset.unique_patterns(ds["x"])
    X = dataset.expand_active(pats)
    w = cnt.astype(float)
    lab_counts = np.zeros((len(pats), 2), int)
    np.add.at(lab_counts, (inv, ds["label"]), 1)
    split_counts = np.zeros((len(pats), 2), int)
    np.add.at(split_counts, (inv, (ds["split"] == "test").astype(int)), 1)
    np.savez(OUT / "patterns.npz", patterns=pats, counts=cnt, inverse=inv,
             label_counts=lab_counts, split_counts=split_counts)

    # Step 4: all cases on unique patterns
    weights = model_ref.load_weights(pruned=True)
    nets = {name: load_net(name) for name in cfg["circuits"]}
    R, desc = {}, {}
    for case in cfg["cases"]:
        cid = case["id"]
        desc[cid] = case["desc"]
        if case["type"] == "model":
            R[cid] = eval_model(case, X, weights)
        else:
            R[cid] = eval_circuit(case, X, nets[case["circuit"]], defaults)
        write_per_sample(cid, R[cid], ds, inv, None)
    circuit_ids = [c["id"] for c in cfg["cases"] if c["type"] == "circuit"]
    case_by_id = {c["id"]: c for c in cfg["cases"]}

    # impedance-scale invariance check (ideal model => identical)
    for cid in circuit_ids:
        c = case_by_id[cid]
        r10 = eval_circuit(c, X, nets[c["circuit"]], defaults, impedance_scale=10)
        assert all(np.allclose(r10[k], R[cid][k], atol=1e-12) for k in R[cid]), cid

    # Step 5.1: mapping fit, rails-inf circuit cases vs case 0 (pre-activation; logits for
    # the output layer). 1inf is the case required by the spec; D1/D2/D3 are diagnostics.
    inf_ids = [c for c in circuit_ids if case_by_id[c]["rails"]["vpos"] is None]
    fit_rows = []
    for cid in inf_ids:
        for key in KEYS:
            a, b, r2, mres = wlinfit(R["0s"][f"{key}_pre"], R[cid][f"{key}_pre"], w)
            fit_rows.append({"case": cid, "neuron": key, "a": a, "b": b, "R2": r2,
                             "max_abs_residual_V": mres})
    with open(OUT / "mapping_fit.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(fit_rows[0]))
        wr.writeheader()
        wr.writerows({k: fmt(v) if isinstance(v, float) else v for k, v in row.items()}
                     for row in fit_rows)

    # Step 5.2: layer error vs 1inf, plus rounding effect (3 vs 1, 4 vs 2)
    main_ids = [c for c in circuit_ids if not case_by_id[c].get("diagnostic")]
    comps = [(c, "1inf") for c in main_ids if c != "1inf"] + [("3", "1"), ("4", "2")]
    err_rows = []
    for c, ref in comps:
        for key in KEYS:
            for stage in ("pre", "post"):
                e = R[c][f"{key}_{stage}"] - R[ref][f"{key}_{stage}"]
                m, s, mx = wstats(e, w)
                err_rows.append({"case": c, "ref": ref, "neuron": key, "stage": stage,
                                 "mean_V": m, "std_V": s, "max_abs_V": mx})
    with open(OUT / "layer_error.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(err_rows[0]))
        wr.writeheader()
        wr.writerows({k: fmt(v) if isinstance(v, float) else v for k, v in row.items()}
                     for row in err_rows)

    # Step 5.3: decomposition
    p0s = R["0s"]["pred"]
    decomp_def = [
        ("出力段の ReLU 化", "0r", "0s"),
        ("理想実装(検証用、劣化 0 のはず)", "D1", "0r"),
        ("正の重みの減衰(POS 側の GND 1k)", "D2", "D1"),
        ("抵抗値の3桁表示(理論値版)", "1inf", "D2"),
        ("クリップ ±5 V", "1", "1inf"),
        ("クリップ +5/−1 V", "2", "1inf"),
        ("E 系列丸め(±5 V)", "3", "1"),
        ("E 系列丸め(+5/−1 V)", "4", "2"),
        ("参考:転記ミス(R16/R22)の有無", "D3", "1inf"),
    ]
    decomp = []
    for label, c, ref in decomp_def:
        flips = int(np.sum(w * (R[c]["pred"] != R[ref]["pred"])))
        dv = (np.max(np.abs(R[c]["margin"] - R[ref]["margin"]))
              if ref not in ("0s", "0r") else None)
        decomp.append((label, f"{c} vs {ref}", f"{agree(R[c]['pred'], R[ref]['pred'], w):.4%}",
                       flips, f"{agree(R[c]['pred'], p0s, w):.4%}",
                       "—" if dv is None else f"{dv * 1e3:.1f}"))

    # Step 6: judgement
    v13_x = ds["x"]
    judge_rows, judge = [], {}
    for cid in circuit_ids:
        c, r = case_by_id[cid], R[cid]
        vpos = c["rails"]["vpos"]
        vneg = c["rails"]["vneg"]
        ag = agree(r["pred"], p0s, w)
        ag_r = agree(r["pred"], R["0r"]["pred"], w)
        ties = int(np.sum(w * (r["pred"] == model_ref.TIE)))
        am = np.abs(r["margin"])
        mmin = am.min()
        p1, p5, p50 = wpercentile(am, w, (1, 5, 50))
        frac_lt = float(np.sum(w * (am < MARGIN_MIN)) / w.sum())
        top = np.max([r[f"{k}_pre"] for k in KEYS], axis=0)  # highest op-amp output
        if vpos is None:
            head, head_ok, n_head = None, None, 0
        else:
            head = vpos - top.max()
            head_ok = head >= RAIL_HEADROOM
            n_head = int(np.sum(w * (vpos - top < RAIL_HEADROOM)))
        lower = {k: int(np.sum(w * (r[f"{k}_clip"] == -1))) for k in KEYS}
        upper = {k: int(np.sum(w * (r[f"{k}_clip"] == 1))) for k in KEYS}
        comp_max = max(r["o0_post"].max(), r["o1_post"].max())
        n_comp = int(np.sum(w * (np.maximum(r["o0_post"], r["o1_post"]) > COMP_IN_MAX)))
        # V13 reference: IN_13 driven by pixel 1 (per sample, all 49 pixels)
        rv = eval_circuit(c, v13_x, nets[c["circuit"]], defaults, input_map={"IN_13": 1})
        ag_v13 = float(np.mean(rv["pred"] == p0s[inv]))
        ok = [ag >= AGREE_MIN, mmin >= MARGIN_MIN, head_ok is not False, comp_max <= COMP_IN_MAX]
        judge[cid] = dict(agree=ag, agree_0r=ag_r, ties=ties, mmin=mmin, p1=p1, p5=p5, p50=p50,
                          frac_lt=frac_lt, head=head, n_head=n_head, lower=lower, upper=upper,
                          comp_max=comp_max, n_comp=n_comp, v13=ag_v13, ok=ok)
        pf = lambda b: "—" if b is None else ("PASS" if b else "FAIL")  # noqa: E731
        judge_rows.append((
            cid + (" (診断)" if c.get("diagnostic") else ""), f"{ag:.2%} {pf(ok[0])}", f"{ag_r:.2%}", ties,
            f"{mmin * 1e3:.1f} mV {pf(ok[1])}",
            f"{p1:.3f} / {p5:.3f} / {p50:.3f}", f"{frac_lt:.2%}",
            "∞ —" if head is None else f"{head:.3f} V {pf(head_ok)}",
            sum(lower.values()),
            f"{comp_max:.3f} V {pf(ok[3])}",
            "PASS" if all(ok) else "FAIL", f"{ag_v13:.2%}"))

    # figures
    for cid in circuit_ids:
        fig_margin_hist(cid, desc[cid], R[cid]["margin"], w)
        fig_low_margin(cid, pats, R[cid]["margin"], R[cid]["pred"], p0s, lab_counts)
        if cid in main_ids and cid != "1inf":
            fig_scatter(cid, R["1inf"], R[cid])
    tie0r = np.flatnonzero(R["0r"]["pred"] == model_ref.TIE)
    fig_tie_patterns(pats, tie0r, lab_counts, "ties_0r.png", "Case 0r: tie patterns")

    # summary data for summary.md / phase2 export
    state = {
        "n_samples": int(w.sum()), "n_unique": len(pats),
        "acc_label_exact": {cid: float(np.mean(R[cid]["pred"][inv] == ds["label"])) for cid in R},
        "ties_0r": int(np.sum(w[tie0r])),
        "judge": judge, "decomp": decomp, "judge_rows": judge_rows,
        "fit": fit_rows, "desc": desc,
    }
    (OUT / "run_state.json").write_text(json.dumps(state, indent=1, default=float,
                                                   ensure_ascii=False))
    np.savez(OUT / "case_results.npz",
             **{f"{cid}__{k}": v for cid, r in R.items() for k, v in r.items()})
    write_summary(state, err_rows)
    print((OUT / "summary.md").read_text())


def write_summary(st, err_rows):
    s = "# Phase 1 結果サマリー:アナログ MLP(MNIST 0/1)\n\n"
    s += (f"- データ:MNIST train+test の 0/1 全 {st['n_samples']} 件"
          f"(有効 24 画素で一意化すると {st['n_unique']} パターン)。"
          "計算は一意パターンで行い、件数で重み付けした。\n")
    s += ("- 基準:**ケース 0s**(学習済みモデル、softmax 出力、回路と同じ枝刈り済み重み)。"
          "ケース 0r は出力段を ReLU に置き換えたもの。\n")
    s += "- 回路:ケース 1/2 は理論値版(転記ミスの R16→69.3k、R22→571k を修正)。ケース 3/4 は丸め版(R116 短絡、R75→68k、R81→560k、R100→4.7k+3.3k)。D1〜D3 は劣化の内訳を示す診断用のケース。\n\n"

    s += "## ケース定義とラベルに対する正解率(参考)\n\n"
    s += md_table(["ケース", "内容", "ラベル正解率"],
                  [(c, st["desc"][c], f"{st['acc_label_exact'][c]:.2%}") for c in st["desc"]])

    s += "\n## 判定表\n\n"
    s += (f"基準:0s との一致率 ≥ {AGREE_MIN:.0%}、最小マージン ≥ {MARGIN_MIN} V、"
          f"上側レール余裕 ≥ {RAIL_HEADROOM} V(全オペアンプ出力)、"
          f"コンパレータ入力 ≤ {COMP_IN_MAX} V。"
          "タイ(両出力 0 V)は不一致として数える。\n\n")
    s += md_table(["ケース", "0s との一致率", "0r との一致率", "タイ", "最小マージン",
                   "マージン p1/p5/p50 [V]", "0.3 V 未満", "上側レール余裕",
                   "下側飽和(件・延べ)", "コンパレータ入力の最大値", "総合",
                   "参考:IN_13=画素1 での一致率"],
                  st["judge_rows"])
    s += "\n下側飽和の内訳(add-sum 出力が V− に到達した件数。ReLU の領域なので許容):\n\n"
    s += md_table(["ケース"] + list(KEYS),
                  [(c, *j["lower"].values()) for c, j in st["judge"].items()])

    s += "\n## 劣化要因の分解\n\n"
    s += ("一致率は、隣接する段階どうしの予測の一致率。反転件数はサンプル数。"
          "Δマージンは、コンパレータ入力差 V(L1_P1)−V(L1_P0) の変化の最大値。\n\n")
    s += md_table(["段階", "比較", "一致率", "反転件数", "0s との一致率", "最大 Δマージン [mV]"],
                  st["decomp"])

    s += "\n## 重み→抵抗変換の確認(ケース 1∞ ほか vs ケース 0、V = a·z + b)\n\n"
    s += ("理想的な変換なら R² = 1、a = 3.3(入力 High 電圧)、b = 0 になる。"
          "D1 は理想実装、D2 は CSV の抵抗値そのもの、D3 は転記ミスを含む回路図どおりの理論値版。\n\n")
    s += md_table(["ケース", "ニューロン", "a", "b [V]", "R²", "最大残差 [V]"],
                  [(f["case"], f["neuron"], f"{f['a']:.5f}", f"{f['b']:.5f}", f"{f['R2']:.8f}",
                    f"{f['max_abs_residual_V']:.2e}") for f in st["fit"]])

    s += "\n## 層ごとの誤差(最大絶対値 [mV]、活性化前/ReLU 後)\n\n"
    tab = {}
    for e in err_rows:
        tab.setdefault((e["case"], e["ref"]), {})[(e["neuron"], e["stage"])] = e["max_abs_V"]
    s += md_table(["比較"] + list(KEYS),
                  [(f"{c} vs {ref}", *[f"{d[(k, 'pre')] * 1e3:.1f} / {d[(k, 'post')] * 1e3:.1f}"
                                        for k in KEYS]) for (c, ref), d in tab.items()])
    s += "\n平均と標準偏差は `layer_error.csv` を参照。\n"

    findings = paths.PROJECT_ROOT / "config" / "phase1_findings.md"
    s += "\n## 所見\n\n"
    s += (findings.read_text(encoding="utf-8") if findings.exists()
          else "(未記入)\n")
    s += ("\n## 図\n\n- `figures/margin_hist_<case>.png`:マージンのヒストグラム\n"
          "- `figures/layer_scatter_<case>.png`:ケース 1∞ に対する層ごとの散布図\n"
          "- `figures/low_margin_<case>.png`:マージンの小さい上位 20 パターン\n")
    (OUT / "summary.md").write_text(s, encoding="utf-8")


if __name__ == "__main__":
    main()
