"""重みの書き出しと読み込み(nn_core の形 ⇔ 配布の重みの npz の形)。

nn_core の MLP.get_weights() / set_weights() は、層ごとの (W, b) のリストを使う。
W の形は (この層のニューロン数, 入力の数)。npz の layer_i_weights は
(入力の数, ニューロン数) なので、相互に変換するときは転置する。
npz は配布の重み(ex3 の --weights に渡すもの)と同じ形にする。

    | キー            | 形      | 内容                                        |
    | layer_0_weights | (49, 2) | [i, j] は画素 i → 隠れニューロン j の重み    |
    | layer_0_bias    | (2,)    | 隠れ層のバイアス                            |
    | layer_1_weights | (2, 2)  | [j, k] は隠れニューロン j → 出力 k の重み    |
    | layer_1_bias    | (2,)    | 出力層のバイアス                            |
"""

from pathlib import Path

import numpy as np

DTYPE = np.float32  # 配布の重みと同じ


def weights_to_arrays(params):
    """nn_core の (W, b) のリストを、npz に書く配列の辞書にする。

    引数:
        params (list[tuple[np.ndarray, np.ndarray]]): MLP.get_weights() の戻り値。
            i 層目の W は shape (ニューロン数, 入力の数)、b は shape (ニューロン数,)。
    戻り値:
        dict[str, np.ndarray]: キーは "layer_{i}_weights" と "layer_{i}_bias"(i = 0, 1, ...)。
            "layer_{i}_weights" は W を転置した shape (入力の数, ニューロン数)。dtype は float32。
    例:
        [49, 2, 2] の MLP → layer_0_weights (49, 2)、layer_0_bias (2,)、
        layer_1_weights (2, 2)、layer_1_bias (2,)
    """
    # 層の番号 i と (W, b) を順に取り出し(enumerate)、W は転置して、
    # どちらも DTYPE にして辞書に入れる
    raise NotImplementedError


def arrays_to_weights(arrays):
    """npz の配列の辞書を、MLP.set_weights() に渡せる (W, b) のリストにする。

    引数:
        arrays (Mapping[str, np.ndarray]): "layer_{i}_weights"(shape (入力の数, ニューロン数))と
            "layer_{i}_bias" を、i = 0 から順に持つ辞書(np.load の戻り値でもよい)。
    戻り値:
        list[tuple[np.ndarray, np.ndarray]]: 層ごとの (W, b)。W は転置した
            shape (ニューロン数, 入力の数)。どちらも float64。
    例外:
        ValueError: layer_0 のキーがない、重みとバイアスの片方しかない、
            または重みとバイアスの形が合わないとき。
    """
    # 1. i = 0, 1, ... と、"layer_{i}_weights" があるあいだ繰り返す
    # 2. 重みは転置して float64 に、バイアスは float64 にして、(W, b) をリストに加える
    # 3. 1 層も読めなかった・形が合わないときは ValueError(メッセージは英語)
    raise NotImplementedError


def save_weights(params, path):
    """nn_core の (W, b) のリストを、配布の重みと同じ形の npz に書き出す。

    引数:
        params (list[tuple[np.ndarray, np.ndarray]]): MLP.get_weights() の戻り値。
        path (str | pathlib.Path): 書き出す npz のパス。
    戻り値:
        pathlib.Path: 書き出したファイルのパス。
    """
    # weights_to_arrays で辞書にし、np.savez(f, **辞書) で書き出す。
    # np.savez にパスを渡すと、拡張子が .npz でないとき勝手に .npz を足すので、
    # open(path, "wb") で開いたファイル f を渡すとよい
    raise NotImplementedError


def load_weights(path):
    """npz の重みを読み、MLP.set_weights() に渡せる (W, b) のリストにする。

    引数:
        path (str | pathlib.Path): npz ファイルのパス
            (配布の重み、または save_weights で書いたもの)。
    戻り値:
        list[tuple[np.ndarray, np.ndarray]]: 層ごとの (W, b)(arrays_to_weights と同じ)。
    例外:
        FileNotFoundError: ファイルがないとき。
        ValueError: arrays_to_weights と同じ。
    """
    # with np.load(path) as data: の中で arrays_to_weights を呼ぶ
    # (with の外では data の中身を読めないので、中で変換を済ませる)
    raise NotImplementedError
