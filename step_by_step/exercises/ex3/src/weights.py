"""重みの読み込み、使う画素の指定の解釈、枝刈り、出力層のまとめ。"""

import numpy as np

NUM_PIXELS = 49  # 7×7 の画素
IMAGE_WIDTH = 7  # 画素 k は (行, 列) = (k // 7, k % 7)(行優先)
OUT_SCALE = 0.25  # 回路の出力 y = (o1 - o0) × 0.25
WEIGHT_KEYS = ("layer_0_weights", "layer_0_bias", "layer_1_weights", "layer_1_bias")


def load_weights(path):
    """npz ファイルから重みを読み込む。

    引数:
        path (str | pathlib.Path): npz ファイルのパス。
    戻り値:
        dict[str, np.ndarray]: キーは WEIGHT_KEYS の 4 つ。値は float64 の配列。
            "layer_0_weights": shape (49, H)。[i, j] は画素 i → 隠れニューロン j の重み
            "layer_0_bias":    shape (H,)
            "layer_1_weights": shape (H, 2)。[j, k] は隠れニューロン j → 出力 k の重み
            "layer_1_bias":    shape (2,)
        配布の重みでは H = 2。
    例外:
        FileNotFoundError: ファイルがないとき。
        ValueError: キーが足りない、または形が上のとおりでないとき。
    """
    # 1. np.load で開く(with 文で使うと、読み終わったらファイルが閉じる)
    # 2. 4 つのキーがあるか確かめ、float64 の配列にして辞書に入れる
    # 3. 形が [49, H, 2] の MLP になっているか確かめる
    raise NotImplementedError


def parse_pixels(text):
    """--pixels の文字列を、使う画素の番号のリストにする。

    引数:
        text (str | None): コンマ区切りの画素の番号(0〜48)。前後の空白は無視する。
            None(--pixels を省略)なら 49 画素すべてを使う。
    戻り値:
        list[int]: 画素の番号の昇順のリスト。
    例外:
        ValueError: 整数でない・範囲外・重複・空の項目があるとき(メッセージは英語)。
    例:
        parse_pixels("31,23,24") → [23, 24, 31]
        parse_pixels(None) → [0, 1, ..., 48]
        parse_pixels("49")、parse_pixels("23,23")、parse_pixels("a") → ValueError
    """
    # 1. None なら 0〜48 のすべて
    # 2. コンマで分け、1 つずつ整数にする(できなければ ValueError)
    # 3. 範囲外・重複なら ValueError
    # 4. 昇順に並べて返す
    raise NotImplementedError


def prune(w0, pixels):
    """使わない画素の重みを 0 にする(ソフト枝刈り)。

    引数:
        w0 (np.ndarray): 入力 → 隠れ層の重み。shape (49, H)。
        pixels (list[int]): 使う画素の番号。
    戻り値:
        np.ndarray: shape (49, H) の新しい配列。pixels の行は w0 と同じ値、ほかの行は 0。
            w0 自体は変更しない。
    """
    # 0 の配列を作り、使う画素の行だけを w0 から写す
    raise NotImplementedError


def merge_output_layer(w1, b1):
    """出力層の 2 個の出力を、差 y = (o1 - o0) × 0.25 を作る 1 個のニューロン out にまとめる。

    引数:
        w1 (np.ndarray): 隠れ層 → 出力層の重み。shape (H, 2)。列 0 がクラス '0'、列 1 がクラス '1'。
        b1 (np.ndarray): 出力層のバイアス。shape (2,)。
    戻り値:
        tuple[np.ndarray, float]: (out への重み shape (H,), out のバイアス)。
            重み [j] = 0.25 × (w1[j, 1] - w1[j, 0])、バイアス = 0.25 × (b1[1] - b1[0])。
    例:
        w1 = [[1, 3], [2, 0]]、b1 = [0.4, 0] → ([0.5, -0.5], -0.1)
    """
    # クラス '1' の列からクラス '0' の列を引き、OUT_SCALE を掛ける(バイアスも同じ)
    raise NotImplementedError
