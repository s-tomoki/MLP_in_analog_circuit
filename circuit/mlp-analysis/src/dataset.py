"""MNIST 0/1 dataset -> 7x7 binary patterns, reusing the training-time Converter."""

import sys

import numpy as np

import paths

sys.path.insert(0, str(paths.repo("preprocess_dir")))
import converter  # noqa: E402  (model/mlp_in_keras/converter.py, used at training time)

# Pixels wired to the circuit (1-based k = 7*row + col + 1)
ACTIVE_PIXELS = [10, 11, 12, 13, 16, 17, 18, 19, 20, 23, 24, 25, 26, 27,
                 30, 31, 32, 33, 34, 37, 38, 39, 40, 41]
ACTIVE_IDX = np.array(ACTIVE_PIXELS) - 1


def load_binary_01():
    """Return dict with x (n,49) in {0,1}, label, split ('train'/'test'), index in split.

    Same pipeline as mlp_in_keras_bmnist.py Case 4:
    pooling_4x4 -> extract_labels([0,1]) -> binarize(>127 -> 255) -> /255 (Trainer).
    """
    d = np.load(paths.repo("mnist_npz"))
    cvt = converter.Converter()
    xtr, xte = cvt.pooling_4x4(d["x_train"], d["x_test"])
    (xtr, ytr), (xte, yte) = cvt.extract_labels([0, 1], xtr, d["y_train"], xte, d["y_test"])
    xtr, xte = cvt.binarize(xtr, xte)
    idx_tr = np.flatnonzero(np.isin(d["y_train"], [0, 1]))
    idx_te = np.flatnonzero(np.isin(d["y_test"], [0, 1]))
    x = np.concatenate([xtr, xte]).astype(np.float64) / 255.0
    return {
        "x": x,
        "label": np.concatenate([ytr, yte]).astype(int),
        "split": np.array(["train"] * len(ytr) + ["test"] * len(yte)),
        "src_index": np.concatenate([idx_tr, idx_te]),
    }


def unique_patterns(x, pixel_idx=ACTIVE_IDX):
    """Unique rows of x[:, pixel_idx]. Returns (patterns, inverse, counts)."""
    pats, inv, cnt = np.unique(x[:, pixel_idx], axis=0, return_inverse=True, return_counts=True)
    return pats, inv.ravel(), cnt


def expand_active(pats, pixel_idx=ACTIVE_IDX):
    """Embed active-pixel patterns back into full 49-pixel vectors (others = 0)."""
    full = np.zeros((len(pats), 49))
    full[:, pixel_idx] = pats
    return full
