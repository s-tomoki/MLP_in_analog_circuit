"""抵抗 1 本についての計算: 理想の抵抗値、つなぐ側、開放の判定、手持ちの値への丸め。

抵抗値の単位はすべて kΩ。
"""

import math

# 手持ちの抵抗(kΩ、昇順)。330 kΩ・680 kΩ・1 MΩ はない
STOCK_KOHM = (
    0.1,
    0.15,
    0.22,
    0.33,
    0.47,
    0.68,
    1.0,
    1.5,
    2.2,
    3.3,
    4.7,
    6.8,
    10.0,
    15.0,
    22.0,
    33.0,
    47.0,
    68.0,
    100.0,
    150.0,
    220.0,
    470.0,
)
RF_KOHM = 10.0  # 帰還抵抗 Rf(kΩ)
LIMIT_KOHM = 470.0  # 理想値がこれを超える抵抗は付けない(手持ちの最大値、kΩ)
TIE_TOLERANCE = 1e-12  # 相対誤差の差がこれ未満なら「同じ」とみなす


def ideal_resistance(weight):
    """重み w を実現する理想の抵抗値 R = Rf / |w| を返す。

    引数:
        weight (float): 重み。正でも負でもよい。バイアスもそのまま渡す
            (Vcc = 3.3 V からの入力として、画素と同じ式で扱う)。
    戻り値:
        float: 抵抗値(kΩ)。w = 0 なら math.inf。
    例:
        ideal_resistance(0.5) → 20.0、ideal_resistance(-0.25) → 40.0、
        ideal_resistance(0.0) → math.inf
    """
    if weight == 0:
        return math.inf
    return RF_KOHM / abs(weight)


def side_of(weight):
    """抵抗をつなぐオペアンプの入力の側を返す。

    引数:
        weight (float): 0 でない重み。
    戻り値:
        str: w > 0 なら "+"(非反転入力)、w < 0 なら "-"(反転入力)。
    例外:
        ValueError: w = 0 のとき(抵抗を付けないので側はない)。
    例:
        side_of(0.3) → "+"、side_of(-0.3) → "-"
    """
    if weight > 0:
        return "+"
    if weight < 0:
        return "-"
    raise ValueError("weight 0 has no side (the resistor is left open)")


def is_open(r_ideal_kohm):
    """理想値が大きすぎて、抵抗を付けない(開放にする)かどうか。

    引数:
        r_ideal_kohm (float): 理想の抵抗値(kΩ)。math.inf でもよい。
    戻り値:
        bool: r_ideal_kohm > LIMIT_KOHM(470 kΩ)なら True。470 kΩ ちょうどは False(付ける)。
    例:
        is_open(470.0) → False、is_open(470.1) → True、is_open(math.inf) → True
    """
    return r_ideal_kohm > LIMIT_KOHM


def round_to_stock(r_kohm):
    """抵抗値を、手持ちの 22 種類(STOCK_KOHM)のうち最も近いものに丸める。

    「近さ」は相対誤差 |log(R_stock / r)| で測る。
    誤差が同じ(差が TIE_TOLERANCE 未満)なら小さい方を選ぶ。

    引数:
        r_kohm (float): 正の抵抗値(kΩ)。
    戻り値:
        float: STOCK_KOHM のどれか(kΩ)。
    例:
        round_to_stock(18.0) → 15.0、round_to_stock(20.0) → 22.0、
        round_to_stock(330.0) → 470.0(330 kΩ はない)、
        round_to_stock(math.sqrt(10 * 15)) → 10.0(誤差が同じなので小さい方)
    """
    errors = [abs(math.log(stock / r_kohm)) for stock in STOCK_KOHM]
    best = min(errors)
    # STOCK_KOHM は昇順なので、条件を満たす最初の値が「同じ誤差のうち小さい方」
    for stock, error in zip(STOCK_KOHM, errors):
        if error < best + TIE_TOLERANCE:
            return stock
    raise AssertionError("unreachable")
