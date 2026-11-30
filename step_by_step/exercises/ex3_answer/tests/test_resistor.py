"""抵抗 1 本についての計算のテスト。

テスト対象: resistor(ideal_resistance, side_of, is_open, round_to_stock)
"""

import math

import pytest
from resistor import (
    LIMIT_KOHM,
    RF_KOHM,
    STOCK_KOHM,
    ideal_resistance,
    is_open,
    round_to_stock,
    side_of,
)


@pytest.mark.parametrize(
    ("weight", "expected"),
    [(0.5, 20.0), (-0.25, 40.0), (1.0, 10.0), (2.0, 5.0)],
)
def test_ideal_resistance_is_rf_over_abs_weight(weight, expected):
    """理想値は Rf / |w|(Rf = 10 kΩ)。負の重みでも正の値になる。

    条件: w = 0.5、-0.25、1.0、2.0。
    期待: 20、40、10、5 kΩ(許容誤差 rel=1e-12)。
    """
    # 準備 (Arrange): 引数の weight と expected
    # 実行 (Act)
    r = ideal_resistance(weight)
    # 検証 (Assert)
    assert r == pytest.approx(expected, rel=1e-12)


def test_ideal_resistance_of_zero_weight_is_infinite():
    """w = 0 の理想値は無限大(0 で割った例外にならない)。

    期待: math.inf が返る。
    """
    # 実行 (Act)
    r = ideal_resistance(0.0)
    # 検証 (Assert)
    assert r == math.inf


def test_rf_is_10_kohm():
    """帰還抵抗 Rf は 10 kΩ、開放の上限は 470 kΩ(手持ちの最大値)。"""
    # 検証 (Assert)
    assert RF_KOHM == 10.0
    assert LIMIT_KOHM == 470.0 == max(STOCK_KOHM)


@pytest.mark.parametrize(
    ("weight", "expected"), [(0.3, "+"), (1e-30, "+"), (-0.3, "-"), (-1e-30, "-")]
)
def test_side_of_follows_sign_of_weight(weight, expected):
    """正の重みは非反転入力 "+"、負の重みは反転入力 "-"。

    条件: ±0.3 と、0 に非常に近い ±1e-30。
    期待: 正なら "+"、負なら "-"。
    """
    # 実行 (Act)
    side = side_of(weight)
    # 検証 (Assert)
    assert side == expected


def test_side_of_zero_weight_raises():
    """w = 0 には側がない(抵抗を付けない)。

    期待: ValueError。
    """
    # 実行 (Act) と 検証 (Assert)
    with pytest.raises(ValueError):
        side_of(0.0)


@pytest.mark.parametrize(
    ("r_ideal", "expected"),
    [
        (470.0, False),  # 470 kΩ ちょうどは付ける
        (469.9, False),
        (470.0001, True),  # 超えたら開放
        (500.0, True),  # 上限を 705 kΩ などにしていたら検出できる
        (math.inf, True),  # w = 0
    ],
)
def test_is_open_above_470_kohm(r_ideal, expected):
    """理想値が 470 kΩ を超えると開放、470 kΩ ちょうどは開放にしない。

    条件: 470、469.9、470.0001、500 kΩ と無限大(w = 0)。
    期待: 470.0001 以上と無限大だけ True。
    """
    # 実行 (Act)
    result = is_open(r_ideal)
    # 検証 (Assert)
    assert result is expected


def test_round_exact_stock_values_unchanged():
    """ちょうど手持ちの値なら、その値のまま。

    条件: 手持ちの 22 種類すべて。
    期待: 同じ値が返る。
    """
    for stock in STOCK_KOHM:
        # 実行 (Act)
        rounded = round_to_stock(stock)
        # 検証 (Assert)
        assert rounded == stock


@pytest.mark.parametrize(
    ("r", "expected"),
    [
        (12.0, 10.0),  # 10 と 15 の間: log(12/10)=0.182 < log(15/12)=0.223
        (12.5, 15.0),  # log(12.5/10)=0.223 > log(15/12.5)=0.182
        (18.0, 15.0),  # 15 と 22 の間
        (20.0, 22.0),
        (40.0, 47.0),  # 差では 33 と 47 の差が同じ 7 でも、比では 47 の方が近い
        (330.0, 470.0),  # 330 kΩ はない: log(330/220)=0.405 > log(470/330)=0.354
        (300.0, 220.0),  # log(300/220)=0.310 < log(470/300)=0.449
    ],
)
def test_round_between_two_values_uses_relative_error(r, expected):
    """2 つの手持ちの値の間は、相対誤差 |log(R_stock / r)| が小さい方に丸める。

    条件: 10〜15、15〜22、33〜47、220〜470 の間の値。
    期待: 比で近い方(差で近い方とは限らない)。
    """
    # 実行 (Act)
    rounded = round_to_stock(r)
    # 検証 (Assert)
    assert rounded == expected


@pytest.mark.parametrize(
    ("low", "high"), [(10.0, 15.0), (220.0, 470.0), (0.1, 0.15), (68.0, 100.0)]
)
def test_round_tie_picks_smaller(low, high):
    """相対誤差が同じ(2 つの値の幾何平均)なら、小さい方を選ぶ。

    条件: r = √(low × high)。浮動小数の誤差の範囲で、両方への相対誤差が同じ。
    期待: low。
    """
    # 準備 (Arrange)
    r = math.sqrt(low * high)
    # 実行 (Act)
    rounded = round_to_stock(r)
    # 検証 (Assert)
    assert rounded == low


def test_round_just_above_tie_picks_larger():
    """幾何平均より少しでも大きければ、大きい方を選ぶ(「同じ」とみなす幅が広すぎない)。

    条件: r = √(10 × 15) × (1 + 1e-9)。
    期待: 15。
    """
    # 準備 (Arrange)
    r = math.sqrt(10.0 * 15.0) * (1 + 1e-9)
    # 実行 (Act)
    rounded = round_to_stock(r)
    # 検証 (Assert)
    assert rounded == 15.0


@pytest.mark.parametrize(
    ("r", "expected"), [(0.01, 0.1), (0.1, 0.1), (470.0, 470.0), (1000.0, 470.0)]
)
def test_round_at_ends_of_range(r, expected):
    """範囲の端: 最小値 0.1 kΩ より小さい値・最大値 470 kΩ より大きい値。

    条件: 0.01、0.1、470、1000 kΩ。
    期待: 0.1 以下は 0.1、470 以上は 470(範囲の外でもエラーにしない)。
    """
    # 実行 (Act)
    rounded = round_to_stock(r)
    # 検証 (Assert)
    assert rounded == expected
