"""抵抗値の表の組み立てと CSV の書き出しのテスト。

テスト対象: table(format_row, build_table, write_csv)
"""

import numpy as np
import pytest
from opamp import Connection
from table import HEADER, build_table, format_row, write_csv


def small_weights():
    """手計算しやすい重み。画素 23・24 と、使わない画素 0 にだけ 0 でない重みがある。

    h0_0: px23 = -0.25(40 → 47 kΩ、"-")、px24 = +0.5(20 → 22 kΩ、"+")、バイアス 0.2
    h0_1: px23 = +1.0(10 kΩ)、px24 = 0(開放)、バイアス 0
    出力層: W1 = [[0, 4], [4, 0]]、b1 = [0, 0.4] → out への重み [1, -1]、バイアス 0.1
    """
    w0 = np.zeros((49, 2))
    w0[0] = [0.9, 0.9]  # 使わない画素(枝刈りで 0 になる)
    w0[23] = [-0.25, 1.0]
    w0[24] = [0.5, 0.0]
    return {
        "layer_0_weights": w0,
        "layer_0_bias": np.array([0.2, 0.0]),
        "layer_1_weights": np.array([[0.0, 4.0], [4.0, 0.0]]),
        "layer_1_bias": np.array([0.0, 0.4]),
    }


def test_format_row_pixel():
    """画素の行: 行・列は (k // 7, k % 7)、重みは %.4f、理想値は %.2f、抵抗値は %g。

    条件: px23(行 3、列 2)、w = -0.25、"-"、理想 40 kΩ、47 kΩ。
    期待: ["0", "h0_0", "px23", "3", "2", "-0.2500", "-", "40.00", "47"]。
    """
    # 準備 (Arrange)
    conn = Connection("px23", -0.25, "-", 40.0, 47.0)
    # 実行 (Act)
    row = format_row(0, "h0_0", conn, 23)
    # 検証 (Assert)
    assert row == ["0", "h0_0", "px23", "3", "2", "-0.2500", "-", "40.00", "47"]


@pytest.mark.parametrize(
    ("conn", "expected"),
    [
        (Connection("Rf", None, "feedback", 10.0, 10.0), ["", "", "", "feedback", "10.00", "10"]),
        (Connection("Rk", None, "-", 4.6612, 4.7), ["", "", "", "-", "4.66", "4.7"]),
        (Connection("Rk", None, "open", None, None), ["", "", "", "open", "", ""]),
        (Connection("Vcc", 0.0123456, "open", None, None), ["", "", "0.0123", "open", "", ""]),
        (Connection("h0_1", 1.0, "+", 9.5, 0.1), ["", "", "1.0000", "+", "9.50", "0.1"]),
        (Connection("px8", -1e-34, "open", None, None), ["1", "1", "-0.0000", "open", "", ""]),
    ],
)
def test_format_row_blank_and_number_formats(conn, expected):
    """画素以外の行の行・列は空欄、None の値も空欄。%g は余分な 0 を付けない(10、4.7、0.1)。

    条件: Rf・Rk・開放の Rk・開放の Vcc・前の層の出力・ごく小さい負の重みの画素(px8)。
    期待: 4 列目以降(pixel_row から)が expected と同じ。
    """
    # 準備 (Arrange)
    pixel = 8 if conn.input == "px8" else None
    # 実行 (Act)
    row = format_row(1, "out", conn, pixel)
    # 検証 (Assert)
    assert row[:3] == ["1", "out", conn.input]
    assert row[3:] == expected


def test_build_table_rows_and_order():
    """行の順と、載せる画素。

    条件: small_weights、使う画素 [23, 24]。
    期待:
        - (neuron, input) の順が h0_0: px23, px24, Vcc, Rf, Rk → h0_1: 同じ
          → out: h0_0, h0_1, Vcc, Rf, Rk。
        - 使わない画素 px0 は載らない。開放の px24(h0_1)は "open" の行として残る。
        - 層は h0_* が 0、out が 1。
    """
    # 準備 (Arrange)
    weights = small_weights()
    # 実行 (Act)
    rows = build_table(weights, [23, 24])
    # 検証 (Assert)
    hidden = ["px23", "px24", "Vcc", "Rf", "Rk"]
    expected = (
        [("0", "h0_0", name) for name in hidden]
        + [("0", "h0_1", name) for name in hidden]
        + [("1", "out", name) for name in ["h0_0", "h0_1", "Vcc", "Rf", "Rk"]]
    )
    assert [tuple(row[:3]) for row in rows] == expected
    h0_1_px24 = rows[6]
    assert h0_1_px24[2] == "px24" and h0_1_px24[6] == "open"


def test_build_table_values():
    """各行の値(手計算)。枝刈りと出力層のまとめが表に反映される。

    条件: small_weights、使う画素 [23, 24]。
    期待:
        - h0_0 の px23 は "-" 47 kΩ、px24 は "+" 22 kΩ、Vcc は "+" 47 kΩ、
          Rk は "+" 22 kΩ(README の例)。
        - out への重みは 0.25 × (W1[j, 1] - W1[j, 0]) = [1, -1]、バイアス 0.1。
          → h0_0 は "+" 10 kΩ、h0_1 は "-" 10 kΩ、Vcc は "+" 100 kΩ。
    """
    # 準備 (Arrange)
    weights = small_weights()
    # 実行 (Act)
    rows = {(row[1], row[2]): row for row in build_table(weights, [23, 24])}
    # 検証 (Assert)
    assert rows[("h0_0", "px23")][5:] == ["-0.2500", "-", "40.00", "47"]
    assert rows[("h0_0", "px24")][5:] == ["0.5000", "+", "20.00", "22"]
    assert rows[("h0_0", "Vcc")][5:] == ["0.2000", "+", "50.00", "47"]
    assert rows[("h0_0", "Rk")][5:] == ["", "+", "18.18", "22"]
    assert rows[("out", "h0_0")][5:] == ["1.0000", "+", "10.00", "10"]
    assert rows[("out", "h0_1")][5:] == ["-1.0000", "-", "10.00", "10"]
    assert rows[("out", "Vcc")][5:] == ["0.1000", "+", "100.00", "100"]


def test_build_table_prunes_unused_pixels():
    """使わない画素の重みは 0 として計算する(Rk に影響しない)。

    条件: small_weights で、画素 0 の重み 0.9 だけを変えて 2 回作る(使う画素は [23, 24])。
    期待: 2 つの表が同じ。
    """
    # 準備 (Arrange)
    weights = small_weights()
    other = small_weights()
    other["layer_0_weights"][0] = [-0.3, 0.7]
    # 実行 (Act)
    rows = build_table(weights, [23, 24])
    other_rows = build_table(other, [23, 24])
    # 検証 (Assert)
    assert rows == other_rows


def test_write_csv_format(tmp_path):
    """CSV の形式: ヘッダつき、ASCII、改行は "\\n"。親のディレクトリがなければ作る。

    条件: 2 行を、まだない sub/ ディレクトリの下に書く。
    期待: ファイルの中身が "ヘッダ\\n行 1\\n行 2\\n"("\\r" を含まない)。
    """
    # 準備 (Arrange)
    rows = [
        ["0", "h0_0", "px23", "3", "2", "-0.2500", "-", "40.00", "47"],
        ["0", "h0_0", "Rf", "", "", "", "feedback", "10.00", "10"],
    ]
    path = tmp_path / "sub" / "out.csv"
    # 実行 (Act)
    write_csv(rows, path)
    # 検証 (Assert)
    expected = (
        ",".join(HEADER)
        + "\n"
        + "0,h0_0,px23,3,2,-0.2500,-,40.00,47\n"
        + "0,h0_0,Rf,,,,feedback,10.00,10\n"
    )
    assert path.read_bytes() == expected.encode("ascii")
