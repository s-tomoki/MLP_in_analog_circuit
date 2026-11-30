"""1 個のニューロン(オペアンプ 1 個)の抵抗: 入力の抵抗・Rf・Rk。

両側のコンダクタンスの和をそろえる条件 Σ₍₊₎ 1/R = Σ₍₋₎ 1/R + 1/Rf を満たすよう、
足りない側に GND への Rk を足す。Rk は丸めた後の抵抗値から計算する。
"""

import math
from dataclasses import dataclass

from resistor import RF_KOHM, ideal_resistance, is_open, round_to_stock, side_of


@dataclass
class Connection:
    """抵抗 1 本(または開放)。抵抗値の表の 1 行に当たる。

    属性:
        input (str): 入力の名前。"px23"(画素)、"h0_0"(前の層の出力)、"Vcc"、"Rf"、"Rk"
        weight (float | None): 重み。"Rf"・"Rk" は None
        side (str): "+"(非反転入力)、"-"(反転入力)、"open"(付けない)、"feedback"("Rf" だけ)
        r_ideal_kohm (float | None): 理想の抵抗値(kΩ)。"open" なら None
        r_kohm (float | None): 手持ちの値に丸めた抵抗値(kΩ)。"open" なら None
    """

    input: str
    weight: float | None
    side: str
    r_ideal_kohm: float | None
    r_kohm: float | None


def input_connection(name, weight):
    """入力(画素・前の層の出力・Vcc)1 本を、抵抗 1 本か開放にする。

    引数:
        name (str): 入力の名前(例 "px23"、"h0_0"、"Vcc")。
        weight (float): その入力の重み(Vcc ならバイアス)。
    戻り値:
        Connection: w = 0 または理想値 > 470 kΩ なら side = "open"(抵抗値は None)。
            それ以外は side = "+" / "-"、r_ideal_kohm = Rf / |w|、r_kohm = 丸めた値。
    例:
        input_connection("px1", 0.5)  → Connection("px1", 0.5, "+", 20.0, 22.0)
        input_connection("px2", 0.01) → Connection("px2", 0.01, "open", None, None)(1000 kΩ)
    """
    r_ideal = ideal_resistance(weight)
    if is_open(r_ideal):
        return Connection(name, weight, "open", None, None)
    return Connection(name, weight, side_of(weight), r_ideal, round_to_stock(r_ideal))


def conductance_sums(connections, attr="r_kohm"):
    """オペアンプの両側のコンダクタンスの和 (G₊, G₋) を求める。

    G₊ = Σ₍₊₎ 1/R、G₋ = Σ₍₋₎ 1/R + 1/Rf。side が "+"・"-" の接続だけを数える
    ("open"・"feedback" は数えない。Rf は 1/Rf として G₋ に必ず入れる)。

    引数:
        connections (list[Connection]): 1 個のニューロンの接続。
        attr (str): 抵抗値として使う属性の名前。
            "r_kohm"(丸めた値、Rk の計算に使う)か "r_ideal_kohm"(理想値、表の参考値に使う)。
            getattr(conn, attr) で値を取り出せる。
    戻り値:
        tuple[float, float]: (G₊, G₋)。単位は 1/kΩ。
    例:
        "+" に 22 kΩ、"-" に 47 kΩ → (1/22, 1/47 + 1/10)
    """
    g = {"+": 0.0, "-": 1.0 / RF_KOHM}
    for conn in connections:
        if conn.side in g:
            g[conn.side] += 1.0 / getattr(conn, attr)
    return g["+"], g["-"]


def compensation(g_plus, g_minus):
    """両側の和をそろえるために足す、GND への抵抗 Rk の側と値を求める(丸める前)。

    引数:
        g_plus (float): G₊(1/kΩ)。
        g_minus (float): G₋(1/kΩ、1/Rf を含む)。
    戻り値:
        tuple[str, float]: (つなぐ側, 抵抗値 kΩ)。足りない側に 1 / |G₊ - G₋| を足す。
            G₊ > G₋ なら "-"、G₊ < G₋ なら "+"。差がちょうど 0 なら ("open", math.inf)。
    例:
        compensation(0.1, 0.15) → ("+", 20.0)、compensation(0.1, 0.1) → ("open", math.inf)
    """
    diff = g_plus - g_minus
    if diff == 0:
        return "open", math.inf
    return ("-" if diff > 0 else "+"), 1.0 / abs(diff)


def convert_neuron(inputs, bias):
    """1 個のニューロンの抵抗をすべて求める。

    手順: 各入力と Vcc を丸める → 丸めた値で Rk を計算する → Rk を丸める。
    Rk が 470 kΩ を超える、または差がちょうど 0 なら Rk は "open"。

    引数:
        inputs (list[tuple[str, float]]): [(入力の名前, 重み), ...]。表に載せる順に並べる。
            例 [("px23", -0.2), ("px24", 0.6)]、出力層なら [("h0_0", 1.0), ("h0_1", -0.8)]
        bias (float): バイアス(Vcc = 3.3 V からの入力の重み)。
    戻り値:
        list[Connection]: 入力(inputs の順)→ "Vcc" → "Rf" → "Rk" の順。長さは len(inputs) + 3。
            "Rf" は Connection("Rf", None, "feedback", 10.0, 10.0)。
            "Rk" の r_ideal_kohm は、理想値から同じ式で計算した参考値(差が 0 なら None)。
            "Rk" の r_kohm は、丸めた値から計算した Rk を丸めた値。
    例:
        convert_neuron([("a", 0.5), ("b", -0.25)], 0.2) の最後の要素
        → Connection("Rk", None, "+", 18.18..., 22.0)
    """
    connections = [input_connection(name, weight) for name, weight in inputs]
    connections.append(input_connection("Vcc", bias))
    connections.append(Connection("Rf", None, "feedback", RF_KOHM, RF_KOHM))

    # Rk は丸めた値から計算する。表の理想値は、理想値から計算した参考値
    side, r_k = compensation(*conductance_sums(connections, "r_kohm"))
    if side == "open" or is_open(r_k):
        connections.append(Connection("Rk", None, "open", None, None))
    else:
        _, r_k_ideal = compensation(*conductance_sums(connections, "r_ideal_kohm"))
        r_k_ideal = None if math.isinf(r_k_ideal) else r_k_ideal
        connections.append(Connection("Rk", None, side, r_k_ideal, round_to_stock(r_k)))
    return connections
