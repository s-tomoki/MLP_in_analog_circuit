"""Step 1: confirm preprocessing, output order, pruning, dataset counts."""

import json

import numpy as np

import dataset
import model_ref
import paths


def load_pwl_patterns(n_patterns=20):
    """Pixel values (n_patterns, 49) in {0,1} read from pwl_pixel_k.txt at t = 0,1,..."""
    out = np.zeros((n_patterns, 49))
    for k in range(1, 50):
        pts = np.loadtxt(paths.repo("pwl_dir") / f"pwl_pixel_{k}.txt", comments="#")
        for t in range(n_patterns):
            v = pts[pts[:, 0] <= t + 1e-9][-1, 1]
            out[t, k - 1] = v / 3.3
    return out


def main():
    ds = dataset.load_binary_01()
    x, y, split = ds["x"], ds["label"], ds["split"]
    rep = {}

    rep["n_total"] = int(len(y))
    rep["n_by_split_label"] = {
        f"{s}_{d}": int(np.sum((split == s) & (y == d))) for s in ("train", "test") for d in (0, 1)
    }
    rep["binary_values"] = sorted(np.unique(x).tolist())

    # bit-exact check against training-time generated PWL (test set, first 10 of 0 then 1)
    te = split == "test"
    ref = np.concatenate([x[te & (y == 0)][:10], x[te & (y == 1)][:10]])
    pwl = load_pwl_patterns()
    rep["pwl_bit_exact"] = bool(np.array_equal(ref, pwl))

    # pixels outside the 24 active ones
    inactive = np.setdiff1d(np.arange(49), dataset.ACTIVE_IDX)
    rep["inactive_pixels_ever_on"] = {
        int(k + 1): int(x[:, k].sum()) for k in inactive if x[:, k].any()
    }

    # unique patterns
    rep["unique_49"] = int(len(np.unique(x, axis=0)))
    rep["unique_24"] = int(len(dataset.unique_patterns(x)[0]))

    # pruning
    full = model_ref.load_weights(pruned=False)
    prn = model_ref.load_weights(pruned=True)
    diff = [(i, k) for i in range(49) for k in range(2) if full[0][i, k] != prn[0][i, k]]
    rep["pruned_layer0"] = [
        {"pixel": i + 1, "neuron": k, "w": float(full[0][i, k])}
        for i, k in diff if abs(full[0][i, k]) > 1e-20
    ]
    rep["pruned_layer0_tiny_count(|w|<1e-20)"] = int(sum(abs(full[0][i, k]) <= 1e-20 for i, k in diff))
    rep["pruned_other"] = bool(
        not np.array_equal(full[1], prn[1]) or not np.array_equal(full[2], prn[2])
        or not np.array_equal(full[3], prn[3])
    )
    wmax_inactive = np.abs(prn[0][inactive]).max()
    rep["pruned_w0_max_abs_on_inactive_pixels"] = float(wmax_inactive)

    # predictions
    f_full = model_ref.forward(x, full)
    f_prn = model_ref.forward(x, prn)
    p_full_s = model_ref.predict_softmax(f_full["z"])
    p0s = model_ref.predict_softmax(f_prn["z"])
    p0r = model_ref.predict_relu(f_prn["z"])

    def acc(p, mask=slice(None)):
        return float(np.mean(p[mask] == y[mask]))

    rep["output_order"] = {
        "acc_if_index0_is_digit0": acc(p0s),
        "acc_if_index0_is_digit1": acc(1 - p0s),
    }
    rep["accuracy_vs_label"] = {
        name: {"all": acc(p), "train": acc(p, split == "train"), "test": acc(p, split == "test")}
        for name, p in (("original_softmax", p_full_s), ("0s", p0s), ("0r", p0r))
    }
    rep["original_vs_0s_disagree"] = int(np.sum(p_full_s != p0s))
    rep["max_abs_logit_diff_original_vs_pruned"] = float(np.abs(f_full["z"] - f_prn["z"]).max())
    tie = p0r == model_ref.TIE
    rep["0r_vs_0s"] = {
        "agree": float(np.mean(p0r == p0s)),
        "n_disagree": int(np.sum(p0r != p0s)),
        "n_tie": int(tie.sum()),
        "n_tie_by_label": {str(d): int(np.sum(tie & (y == d))) for d in (0, 1)},
        "n_non_tie_disagree": int(np.sum((p0r != p0s) & ~tie)),
    }
    # 0s prediction determined by the 24 active pixels alone? (should be, weights pruned)
    pats, inv, cnt = dataset.unique_patterns(x)
    zp = model_ref.forward(dataset.expand_active(pats), prn)["z"]
    rep["unique24_reproduces_0s"] = bool(np.array_equal(model_ref.predict_softmax(zp)[inv], p0s))

    out = paths.project("output_dir")
    out.mkdir(parents=True, exist_ok=True)
    (out / "step1_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
