"""Floating-point reference models (case 0s / 0r)."""

import numpy as np

import paths

TIE = -1


def load_weights(pruned: bool = True):
    """Keras weights (W0 (49,2), b0, W1 (2,2), b1).

    With pruned=True, entries whose resistor is 0 in resistor_values_*.csv
    (i.e. not wired in the circuit) are set to 0.
    """
    md = paths.repo("model_dir")
    w = [np.loadtxt(md / f"layer_{i}_{k}.csv", delimiter=",", ndmin=1)
         for i in (0, 1) for k in ("weights", "bias")]
    w[1] = w[1].reshape(-1)
    w[3] = w[3].reshape(-1)
    if pruned:
        for layer, (wi, bi) in enumerate(((0, 1), (2, 3))):
            r = np.loadtxt(paths.repo("resistor_csv", layer=layer), delimiter=",")
            mask = r != 0.0
            w[wi] = np.where(mask[:-1], w[wi], 0.0)
            w[bi] = np.where(mask[-1], w[bi], 0.0)
    return tuple(w)


def forward(x, weights):
    """x (n,49) in {0,1}. Returns dict of hidden pre/post and output logits."""
    w0, b0, w1, b1 = weights
    h_pre = x @ w0 + b0
    h = np.maximum(h_pre, 0.0)
    z = h @ w1 + b1
    return {"h_pre": h_pre, "h": h, "z": z}


def predict_softmax(z):
    """Case 0s: argmax of softmax (== argmax of logits)."""
    return np.argmax(z, axis=1)


def predict_relu(z):
    """Case 0r: ReLU on logits then compare; both 0 (equal) -> TIE."""
    o = np.maximum(z, 0.0)
    return np.where(o[:, 1] > o[:, 0], 1, np.where(o[:, 0] > o[:, 1], 0, TIE))


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
