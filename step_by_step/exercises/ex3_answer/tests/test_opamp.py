"""1 個のニューロンの抵抗(入力・Rf・Rk)のテスト。

テスト対象: opamp(input_connection, conductance_sums, compensation, convert_neuron)

手計算で確かめやすいよう、重みは 10 / (理想値) の形で与える(例 10 / 12.2 → 理想値 12.2 kΩ)。
"""

import math

import pytest
from opamp import (
    Connection,
    compensation,
    conductance_sums,
    convert_neuron,
    input_connection,
)


def by_input(connections):
    """Connection のリストを、入力の名前 → Connection の辞書にする。"""
    return {conn.input: conn for conn in connections}


def test_input_connection_positive_and_negative():
    """正の重みは "+"、負の重みは "-" につなぎ、理想値と丸めた値を持つ。

    条件: w = 0.5(理想 20 kΩ)と w = -0.25(理想 40 kΩ)。
    期待: ("+", 20, 22) と ("-", 40, 47)(理想値の許容誤差 rel=1e-12)。
    """
    # 実行 (Act)
    plus = input_connection("a", 0.5)
    minus = input_connection("b", -0.25)
    # 検証 (Assert)
    assert (plus.side, plus.r_kohm) == ("+", 22.0)
    assert plus.r_ideal_kohm == pytest.approx(20.0, rel=1e-12)
    assert (minus.side, minus.r_kohm) == ("-", 47.0)
    assert minus.r_ideal_kohm == pytest.approx(40.0, rel=1e-12)


@pytest.mark.parametrize("weight", [0.0, 0.01, -0.01, 10 / 500])
def test_input_connection_open(weight):
    """w = 0、または理想値が 470 kΩ を超える入力は開放。

    条件: w = 0、±0.01(1000 kΩ)、10 / 500(500 kΩ)。
    期待: side = "open"、r_ideal_kohm と r_kohm は None。weight は元の値のまま。
    """
    # 実行 (Act)
    conn = input_connection("a", weight)
    # 検証 (Assert)
    assert conn == Connection("a", weight, "open", None, None)


def test_input_connection_at_limit_is_not_open():
    """理想値が 470 kΩ 以下(470 kΩ の少し手前)なら開放にしない。

    条件: w = 10 / 469(理想 469 kΩ)。
    期待: side = "+"、r_kohm = 470。
    """
    # 実行 (Act)
    conn = input_connection("a", 10 / 469)
    # 検証 (Assert)
    assert (conn.side, conn.r_kohm) == ("+", 470.0)


def test_conductance_sums_include_rf_on_minus_side():
    """G₊ = Σ₍₊₎ 1/R、G₋ = Σ₍₋₎ 1/R + 1/Rf。開放と Rf の行は数えない(Rf は 1/Rf として入る)。

    条件: "+" に 22 kΩ、"-" に 47 kΩ、開放 1 本、Rf の行。
    期待: (1/22, 1/47 + 1/10)(許容誤差 rel=1e-12)。
    """
    # 準備 (Arrange)
    conns = [
        Connection("a", 0.5, "+", 20.0, 22.0),
        Connection("b", -0.25, "-", 40.0, 47.0),
        Connection("c", 0.0, "open", None, None),
        Connection("Rf", None, "feedback", 10.0, 10.0),
    ]
    # 実行 (Act)
    rounded = conductance_sums(conns, "r_kohm")
    ideal = conductance_sums(conns, "r_ideal_kohm")
    # 検証 (Assert)
    assert rounded == pytest.approx((1 / 22, 1 / 47 + 1 / 10), rel=1e-12)
    assert ideal == pytest.approx((1 / 20, 1 / 40 + 1 / 10), rel=1e-12)


@pytest.mark.parametrize(
    ("g_plus", "g_minus", "side", "r_k"),
    [
        (0.15, 0.10, "-", 20.0),  # G₊ が大きい → 足りない "-" 側に足す
        (0.10, 0.15, "+", 20.0),  # G₋ が大きい → 足りない "+" 側に足す
        (0.10, 0.10, "open", math.inf),  # 差がちょうど 0 → 付けない
    ],
)
def test_compensation_side_and_value(g_plus, g_minus, side, r_k):
    """Rk は足りない側に 1 / |G₊ - G₋|。差が 0 なら付けない。

    期待: 上の表のとおり(抵抗値の許容誤差 rel=1e-9)。
    """
    # 実行 (Act)
    result_side, result_r = compensation(g_plus, g_minus)
    # 検証 (Assert)
    assert result_side == side
    assert result_r == pytest.approx(r_k, rel=1e-9)


def test_convert_neuron_order_and_rf():
    """行の順は 入力(与えた順)→ Vcc → Rf → Rk。Rf は 10 kΩ の feedback。

    条件: 入力 3 本(b, a, c の順)とバイアス 0.2。
    期待:
        - 入力の名前の順が ["b", "a", "c", "Vcc", "Rf", "Rk"]。
        - Rf は Connection("Rf", None, "feedback", 10.0, 10.0)。
        - Vcc の重みはバイアス 0.2 で、"+" 側(理想 50 kΩ → 47 kΩ)。
    """
    # 準備 (Arrange)
    inputs = [("b", 0.5), ("a", -0.25), ("c", 0.0)]
    # 実行 (Act)
    conns = convert_neuron(inputs, 0.2)
    # 検証 (Assert)
    assert [c.input for c in conns] == ["b", "a", "c", "Vcc", "Rf", "Rk"]
    assert conns[4] == Connection("Rf", None, "feedback", 10.0, 10.0)
    vcc = conns[3]
    assert (vcc.weight, vcc.side, vcc.r_kohm) == (0.2, "+", 47.0)


def test_convert_neuron_example_from_readme():
    """README の手計算の例: 入力 +0.5・-0.25、バイアス +0.2。

    条件: 丸めると +側 22・47 kΩ(Vcc)、-側 47 kΩ。
        G₊ = 1/22 + 1/47、G₋ = 1/47 + 1/10 → G₊ < G₋、差 = 1/22 - 1/10。
    期待: Rk は "+" 側、1 / (1/10 - 1/22) = 18.33 kΩ → 22 kΩ。
        表の理想値は理想値から計算した 1 / (1/10 + 1/40 - 1/20 - 1/50) = 18.18 kΩ(rel=1e-9)。
    """
    # 実行 (Act)
    rk = convert_neuron([("a", 0.5), ("b", -0.25)], 0.2)[-1]
    # 検証 (Assert)
    assert (rk.input, rk.weight, rk.side, rk.r_kohm) == ("Rk", None, "+", 22.0)
    assert rk.r_ideal_kohm == pytest.approx(1 / (1 / 10 + 1 / 40 - 1 / 20 - 1 / 50), rel=1e-9)


def test_convert_neuron_rk_uses_rounded_values():
    """Rk は丸めた後の値から計算する(理想値から計算しない)。Rf は反転入力側に入れる。

    条件: 入力 +10/12.2(理想 12.2 → 10 kΩ)、-0.5(理想 20 → 22 kΩ)、バイアス 0(開放)。
        丸めた値: G₊ = 1/10、G₋ = 1/22 + 1/10 → 差 -1/22 → "+" 側に 22 kΩ。
        理想値から計算すると 14.70 kΩ → 15 kΩ になってしまう。
        Rf を G₋ に入れ忘れると、"-" 側に 18.33 kΩ → 22 kΩ になってしまう。
    期待: Rk は ("+", 22 kΩ)。表の理想値は 14.70 kΩ(理想値から計算した参考値、rel=1e-9)。
    """
    # 準備 (Arrange)
    inputs = [("a", 10 / 12.2), ("b", -0.5)]
    # 実行 (Act)
    conns = by_input(convert_neuron(inputs, 0.0))
    # 検証 (Assert)
    assert (conns["a"].r_kohm, conns["b"].r_kohm, conns["Vcc"].side) == (10.0, 22.0, "open")
    rk = conns["Rk"]
    assert (rk.side, rk.r_kohm) == ("+", 22.0)
    assert rk.r_ideal_kohm == pytest.approx(1 / (1 / 10 + 1 / 20 - 1 / 12.2), rel=1e-9)


def test_convert_neuron_rk_minus_side():
    """G₊ > G₋ なら Rk は反転入力 "-" 側。

    条件: 入力 +1(10 kΩ)、+0.5(20 → 22 kΩ)、バイアス 0。
        G₊ = 1/10 + 1/22、G₋ = 1/10 → 差 1/22。
    期待: Rk は ("-", 22 kΩ)。
    """
    # 実行 (Act)
    rk = convert_neuron([("a", 1.0), ("b", 0.5)], 0.0)[-1]
    # 検証 (Assert)
    assert (rk.side, rk.r_kohm) == ("-", 22.0)


def test_convert_neuron_rk_open_when_rounded_sums_equal():
    """丸めた値で両側の和がちょうど等しければ Rk は付けない(理想値では差があっても)。

    条件: 入力 +10/12.2(理想 12.2 → 10 kΩ)だけ、バイアス 0。
        丸めた値: G₊ = 1/10 = G₋(1/Rf)→ 差 0。
        理想値から計算すると 55.5 kΩ の Rk が付いてしまう。
    期待: Rk は Connection("Rk", None, "open", None, None)。
    """
    # 実行 (Act)
    rk = convert_neuron([("a", 10 / 12.2)], 0.0)[-1]
    # 検証 (Assert)
    assert rk == Connection("Rk", None, "open", None, None)


def test_convert_neuron_rk_open_above_470_kohm():
    """Rk の値が 470 kΩ を超える(両側の和がほぼ等しい)ときは Rk を付けない。

    条件: 入力 +1(10 kΩ)、+10/220(220 kΩ)、-10/150(150 kΩ)、バイアス 0。
        G₊ = 1/10 + 1/220、G₋ = 1/150 + 1/10 → Rk = 1 / (1/150 - 1/220) = 471.4 kΩ。
    期待: Rk は "open"。上限を 470 kΩ より大きくしていたら、470 kΩ の Rk が付いてしまう。
    """
    # 実行 (Act)
    rk = convert_neuron([("a", 1.0), ("b", 10 / 220), ("c", -10 / 150)], 0.0)[-1]
    # 検証 (Assert)
    assert rk == Connection("Rk", None, "open", None, None)


def test_convert_neuron_large_rk_within_limit_is_attached():
    """Rk の値が大きくても 470 kΩ 以下なら付ける。330 kΩ はないので 220 kΩ に丸める。

    条件: 入力 +1(10 kΩ)、+10/100(100 kΩ)、-10/150(150 kΩ)、バイアス 0。
        G₊ = 1/10 + 1/100、G₋ = 1/150 + 1/10 → Rk = 1 / (1/100 - 1/150) = 300 kΩ。
    期待: Rk は ("-", 220 kΩ)、表の理想値は 300 kΩ(rel=1e-9)。
    """
    # 実行 (Act)
    rk = convert_neuron([("a", 1.0), ("b", 10 / 100), ("c", -10 / 150)], 0.0)[-1]
    # 検証 (Assert)
    assert (rk.side, rk.r_kohm) == ("-", 220.0)
    assert rk.r_ideal_kohm == pytest.approx(300.0, rel=1e-9)
