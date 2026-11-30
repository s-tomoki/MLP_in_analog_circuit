"""再学習で使う画素のマスクと、初期値の枝刈り。

--pixels で指定した画素(回路で使う画素)の、入力層の重みだけを更新する。
マスクは nn_core の重み W と同じ向き (隠れニューロン数, 画素の数) にする。
スライドの M(49 × 2、画素 × 隠れニューロン)を転置したもので、npz の layer_0_weights とも逆向き。

例:
    mask = input_weight_mask([23, 24, 31])  # shape (2, 49)。列 23・24・31 だけが 1
    params = prune_input_weights(load_weights("model_weights.npz"), mask)
    mlp.set_weights(params)  # 使わない画素の重みが 0 の初期値
    optimizer = MaskedOptimizer(GradientDescent(0.001), [mask, None])
"""

import numpy as np

NUM_PIXELS = 49  # 入力の数(7×7)
HIDDEN = 2  # 隠れ層のニューロン数


def input_weight_mask(pixels, num_hidden=HIDDEN, num_pixels=NUM_PIXELS):
    """入力層の重みのマスクを作る。使う画素の列が 1、ほかが 0。

    引数:
        pixels (Sequence[int] | None): 使う画素の番号(0〜num_pixels-1、行優先)。
            None なら全画素を使う(すべて 1)。
        num_hidden (int): 隠れ層のニューロン数(マスクの行の数)。
        num_pixels (int): 画素の数(マスクの列の数)。
    戻り値:
        np.ndarray: shape (num_hidden, num_pixels) の float の配列(0.0 / 1.0)。
            nn_core の 1 層目の W と同じ向きで、[j, i] は画素 i → 隠れニューロン j の重みのマスク。
    例:
        input_weight_mask([1, 3], num_hidden=2, num_pixels=4) → [[0, 1, 0, 1], [0, 1, 0, 1]]
    """
    mask = np.zeros((num_hidden, num_pixels))
    if pixels is None:
        mask[:] = 1.0
    else:
        mask[:, list(pixels)] = 1.0
    return mask


def prune_input_weights(params, mask):
    """入力層の重みのうち、マスクが 0 のもの(使わない画素の重み)を 0 にする(枝刈り)。

    バイアスと、2 層目以降の重みはそのまま。

    引数:
        params (list[tuple[np.ndarray, np.ndarray]]): MLP.get_weights() や load_weights() の戻り値。
            1 層目の W は shape (隠れニューロン数, 画素の数)。
        mask (np.ndarray): input_weight_mask の戻り値。1 層目の W と同じ shape。
    戻り値:
        list[tuple[np.ndarray, np.ndarray]]: 1 層目の W を W × mask に置き換えた新しいリスト
            (引数の params は書き換えない)。MLP.set_weights() に渡せる。
    例外:
        ValueError: mask の shape が 1 層目の W と違うとき。
    """
    W0, b0 = params[0]
    W0 = np.asarray(W0, dtype=float)
    mask = np.asarray(mask, dtype=float)
    if mask.shape != W0.shape:
        raise ValueError(f"mask must have the same shape as W0 {W0.shape}, got {mask.shape}")
    return [(W0 * mask, np.array(b0, dtype=float))] + [
        (np.array(W, dtype=float), np.array(b, dtype=float)) for W, b in params[1:]
    ]
