"""抵抗値の表の組み立てと、CSV の書き出し。"""

import csv
from pathlib import Path

from opamp import convert_neuron
from weights import IMAGE_WIDTH, merge_output_layer, prune

HEADER = [
    "layer",
    "neuron",
    "input",
    "pixel_row",
    "pixel_col",
    "weight",
    "side",
    "R_ideal_kohm",
    "R_kohm",
]


def format_row(layer, neuron, conn, pixel=None):
    """Connection を CSV の 1 行にする。

    引数:
        layer (int): 0(隠れ層)か 1(出力層)。
        neuron (str): ニューロンの名前("h0_0"、"h0_1"、"out")。
        conn (Connection): 抵抗 1 本。
        pixel (int | None): 画素の入力なら画素の番号、それ以外は None。
    戻り値:
        list[str]: HEADER の順の 9 個の文字列。
            pixel_row・pixel_col は pixel // 7・pixel % 7(画素以外は "")。
            weight は "%.4f"、R_ideal_kohm は "%.2f"、R_kohm は "%g"。None の値は ""。
    例:
        format_row(0, "h0_0", Connection("px23", -0.25, "-", 40.0, 47.0), 23)
        → ["0", "h0_0", "px23", "3", "2", "-0.2500", "-", "40.00", "47"]
        format_row(0, "h0_0", Connection("Rf", None, "feedback", 10.0, 10.0))
        → ["0", "h0_0", "Rf", "", "", "", "feedback", "10.00", "10"]
    """
    row, col = ("", "") if pixel is None else (pixel // IMAGE_WIDTH, pixel % IMAGE_WIDTH)
    return [
        str(layer),
        neuron,
        conn.input,
        str(row),
        str(col),
        "" if conn.weight is None else f"{conn.weight:.4f}",
        conn.side,
        "" if conn.r_ideal_kohm is None else f"{conn.r_ideal_kohm:.2f}",
        "" if conn.r_kohm is None else f"{conn.r_kohm:g}",
    ]


def build_table(weights, pixels):
    """抵抗値の表の行(ヘッダを除く)を組み立てる。

    手順: 枝刈り → 隠れ層の各ニューロンを変換 → 出力層をまとめて out を変換。

    引数:
        weights (dict[str, np.ndarray]): load_weights の戻り値。
        pixels (list[int]): 使う画素の番号の昇順のリスト。
            ほかの画素の重みは 0 にし、表にも載せない。
    戻り値:
        list[list[str]]: format_row の戻り値のリスト。
            ニューロンは h0_0 → h0_1 → out の順。各ニューロンの中は、
            入力(隠れ層は pixels の順の "px<番号>"、out は "h0_0" → "h0_1")→ Vcc → Rf → Rk。
            開放になった入力も "open" の行として残す。
            配布の重み(H = 2)なら行の数は 2 × (len(pixels) + 3) + 5。
    """
    w0 = prune(weights["layer_0_weights"], pixels)
    b0 = weights["layer_0_bias"]
    rows = []

    hidden_names = [f"h0_{j}" for j in range(w0.shape[1])]
    for j, name in enumerate(hidden_names):
        inputs = [(f"px{i}", w0[i, j]) for i in pixels]
        conns = convert_neuron(inputs, b0[j])
        for k, conn in enumerate(conns):
            pixel = pixels[k] if k < len(pixels) else None
            rows.append(format_row(0, name, conn, pixel))

    w_out, b_out = merge_output_layer(weights["layer_1_weights"], weights["layer_1_bias"])
    conns = convert_neuron(list(zip(hidden_names, w_out)), b_out)
    rows += [format_row(1, "out", conn) for conn in conns]
    return rows


def write_csv(rows, path):
    """ヘッダ(HEADER)と rows を CSV ファイルに書く。

    引数:
        rows (list[list[str]]): build_table の戻り値。
        path (str | pathlib.Path): 出力するファイル。親のディレクトリがなければ作る。
    ファイルの形式: ASCII のみ、コンマ区切り、改行は "\\n"(Windows でも "\\r\\n" にしない)。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)
