"""重みの読み込み・画素の指定・枝刈り・出力層のまとめのテスト。

テスト対象: weights(load_weights, parse_pixels, prune, merge_output_layer)
"""

import numpy as np
import pytest
from weights import load_weights, merge_output_layer, parse_pixels, prune


def make_weights(hidden=2, seed=0):
    """形 [49, hidden, 2] の乱数の重み(float32、npz と同じ型)の辞書。"""
    rng = np.random.default_rng(seed)
    return {
        "layer_0_weights": rng.normal(size=(49, hidden)).astype(np.float32),
        "layer_0_bias": rng.normal(size=hidden).astype(np.float32),
        "layer_1_weights": rng.normal(size=(hidden, 2)).astype(np.float32),
        "layer_1_bias": rng.normal(size=2).astype(np.float32),
    }


def test_load_weights_returns_float64_arrays(tmp_path):
    """npz の 4 つのキーを、同じ値の float64 の配列として読み込む。

    条件: float32 の重みを np.savez で書いた npz。
    期待: キーが 4 つ、shape と値は元と同じ、dtype は float64。
    """
    # 準備 (Arrange)
    original = make_weights()
    path = tmp_path / "w.npz"
    np.savez(path, **original)
    # 実行 (Act)
    weights = load_weights(path)
    # 検証 (Assert)
    assert set(weights) == set(original)
    for key, value in original.items():
        assert weights[key].dtype == np.float64
        np.testing.assert_array_equal(weights[key], value.astype(np.float64))


def test_load_weights_missing_key_raises(tmp_path):
    """キーが足りない npz は ValueError。

    条件: layer_1_bias のない npz。
    期待: ValueError(メッセージに足りないキーの名前を含む)。
    """
    # 準備 (Arrange)
    original = make_weights()
    del original["layer_1_bias"]
    path = tmp_path / "w.npz"
    np.savez(path, **original)
    # 実行 (Act) と 検証 (Assert)
    with pytest.raises(ValueError, match="layer_1_bias"):
        load_weights(path)


def test_load_weights_wrong_shape_raises(tmp_path):
    """入力が 49 画素でない重みは ValueError。

    条件: layer_0_weights の shape が (48, 2)。
    期待: ValueError。
    """
    # 準備 (Arrange)
    original = make_weights()
    original["layer_0_weights"] = original["layer_0_weights"][:48]
    path = tmp_path / "w.npz"
    np.savez(path, **original)
    # 実行 (Act) と 検証 (Assert)
    with pytest.raises(ValueError):
        load_weights(path)


def test_parse_pixels_sorts_and_strips():
    """コンマ区切りの番号を、昇順の int のリストにする。前後の空白は無視する。

    条件: "31, 23,24"。
    期待: [23, 24, 31]。
    """
    # 実行 (Act)
    pixels = parse_pixels("31, 23,24")
    # 検証 (Assert)
    assert pixels == [23, 24, 31]


def test_parse_pixels_none_means_all_49():
    """--pixels を省略したら 49 画素すべてを使う(エラーにしない)。

    条件: None。
    期待: [0, 1, ..., 48]。
    """
    # 実行 (Act)
    pixels = parse_pixels(None)
    # 検証 (Assert)
    assert pixels == list(range(49))


@pytest.mark.parametrize("text", ["0,48", "48"])
def test_parse_pixels_accepts_ends_of_range(text):
    """範囲の端 0 と 48 は使える。

    期待: エラーにならず、指定した番号が返る。
    """
    # 実行 (Act)
    pixels = parse_pixels(text)
    # 検証 (Assert)
    assert pixels == [int(p) for p in text.split(",")]


@pytest.mark.parametrize("text", ["49", "-1", "23,23", "a", "2.5", "", "23,,24"])
def test_parse_pixels_invalid_raises(text):
    """範囲外・重複・整数でない・空の項目は ValueError。

    条件: "49"・"-1"(範囲外)、"23,23"(重複)、"a"・"2.5"(整数でない)、""・"23,,24"(空)。
    期待: ValueError。
    """
    # 実行 (Act) と 検証 (Assert)
    with pytest.raises(ValueError):
        parse_pixels(text)


def test_prune_zeroes_unused_pixels_only():
    """使わない画素の行だけを 0 にし、使う画素の行は元の値のまま。元の配列は変えない。

    条件: 乱数の W0(49, 2)、使う画素 [23, 24, 31]。
    期待:
        - 23・24・31 行目は元と同じ値、それ以外の行はすべて 0。shape は (49, 2) のまま。
        - 元の W0 は変わっていない。
    """
    # 準備 (Arrange)
    w0 = make_weights()["layer_0_weights"].astype(float)
    before = w0.copy()
    pixels = [23, 24, 31]
    # 実行 (Act)
    pruned = prune(w0, pixels)
    # 検証 (Assert)
    assert pruned.shape == (49, 2)
    np.testing.assert_array_equal(pruned[pixels], w0[pixels])
    unused = [i for i in range(49) if i not in pixels]
    assert np.all(pruned[unused] == 0)
    np.testing.assert_array_equal(w0, before)


def test_merge_output_layer_scale_and_direction():
    """out への重みは 0.25 × (W1[j, 1] - W1[j, 0])、バイアスは 0.25 × (b1[1] - b1[0])。

    条件: W1 = [[1, 3], [2, 0]]、b1 = [0.4, 0](差の向きと 0.25 が分かる値)。
    期待: 重み [0.5, -0.5]、バイアス -0.1(許容誤差 rel=1e-12, abs=1e-15)。
        0.25 を掛け忘れると [2, -2]、差の向きが逆だと [-0.5, 0.5] になる。
    """
    # 準備 (Arrange)
    w1 = np.array([[1.0, 3.0], [2.0, 0.0]])
    b1 = np.array([0.4, 0.0])
    # 実行 (Act)
    w_out, b_out = merge_output_layer(w1, b1)
    # 検証 (Assert)
    assert w_out == pytest.approx([0.5, -0.5], rel=1e-12, abs=1e-15)
    assert b_out == pytest.approx(-0.1, rel=1e-12, abs=1e-15)
