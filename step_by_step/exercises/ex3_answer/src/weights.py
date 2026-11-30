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
    with np.load(path) as data:
        missing = [key for key in WEIGHT_KEYS if key not in data.files]
        if missing:
            raise ValueError(f"{path}: missing keys: {', '.join(missing)}")
        weights = {key: np.asarray(data[key], dtype=float) for key in WEIGHT_KEYS}

    w0, b0 = weights["layer_0_weights"], weights["layer_0_bias"]
    w1, b1 = weights["layer_1_weights"], weights["layer_1_bias"]
    if w0.ndim != 2 or w0.shape[0] != NUM_PIXELS:
        raise ValueError(f"layer_0_weights must have shape ({NUM_PIXELS}, H), got {w0.shape}")
    hidden = w0.shape[1]
    if b0.shape != (hidden,) or w1.shape != (hidden, 2) or b1.shape != (2,):
        raise ValueError(
            f"shapes do not form a [{NUM_PIXELS}, {hidden}, 2] MLP: "
            f"layer_0_bias {b0.shape}, layer_1_weights {w1.shape}, layer_1_bias {b1.shape}"
        )
    return weights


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
    if text is None:
        return list(range(NUM_PIXELS))
    pixels = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            raise ValueError(f"empty pixel index in --pixels {text!r}")
        try:
            pixel = int(item)
        except ValueError:
            raise ValueError(f"pixel index is not an integer: {item!r}") from None
        if not 0 <= pixel < NUM_PIXELS:
            raise ValueError(f"pixel index out of range 0..{NUM_PIXELS - 1}: {pixel}")
        if pixel in pixels:
            raise ValueError(f"duplicate pixel index: {pixel}")
        pixels.append(pixel)
    return sorted(pixels)


def prune(w0, pixels):
    """使わない画素の重みを 0 にする(ソフト枝刈り)。

    引数:
        w0 (np.ndarray): 入力 → 隠れ層の重み。shape (49, H)。
        pixels (list[int]): 使う画素の番号。
    戻り値:
        np.ndarray: shape (49, H) の新しい配列。pixels の行は w0 と同じ値、ほかの行は 0。
            w0 自体は変更しない。
    """
    pruned = np.zeros_like(w0)
    pruned[pixels] = w0[pixels]
    return pruned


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
    w_out = OUT_SCALE * (w1[:, 1] - w1[:, 0])
    b_out = OUT_SCALE * (b1[1] - b1[0])
    return w_out, float(b_out)
