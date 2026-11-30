"""変換スクリプトのスモークテスト: コマンドラインの大まかな動作。

テスト対象: src/main.py(subprocess で実行する)

出力する CSV の形式(ヘッダ・ニューロン・載せる画素・つなぐ側・抵抗値が手持ちの値か)だけを確かめる。
正しい抵抗値かどうかは確かめない。それは自分で書くユニットテストで確かめること。
"""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

EX_DIR = Path(__file__).resolve().parent.parent
MAIN = EX_DIR / "src" / "main.py"
WEIGHTS = EX_DIR / "model_weights.npz"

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
STOCK_KOHM = {
    0.1,
    0.15,
    0.22,
    0.33,
    0.47,
    0.68,
    1,
    1.5,
    2.2,
    3.3,
    4.7,
    6.8,
    10,
    15,
    22,
    33,
    47,
    68,
    100,
    150,
    220,
    470,
}
NEURONS = ["h0_0", "h0_1", "out"]
SIDES = {"+", "-", "open", "feedback"}

# (名前, --pixels の値(None なら省略), 表に載るはずの画素)
CASES = [
    ("3in", "23,24,31", [23, 24, 31]),
    ("6in", "16,19,23,24,31,32", [16, 19, 23, 24, 31, 32]),
    ("all49", None, list(range(49))),
]


def run_main(*args):
    """src/main.py を ex3 のディレクトリで実行し、CompletedProcess を返す。"""
    return subprocess.run(
        [sys.executable, str(MAIN), *args],
        cwd=EX_DIR,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.fixture(scope="module", params=CASES, ids=[case[0] for case in CASES])
def result(request, tmp_path_factory):
    """各 CASES でスクリプトを 1 回だけ実行し、(実行結果, CSV のパス, 期待する画素) を返す。"""
    name, pixels, expected_pixels = request.param
    out = tmp_path_factory.mktemp(name) / f"resistors_{name}.csv"
    args = ["--weights", str(WEIGHTS), "--out", str(out)]
    if pixels is not None:
        args += ["--pixels", pixels]
    return run_main(*args), out, expected_pixels


def read_rows(path):
    """CSV を読み、(ヘッダ, 行の辞書のリスト) を返す。"""
    with open(path, newline="", encoding="ascii") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def test_exits_successfully_and_writes_csv(result):
    """配布の重みで実行すると、終了コード 0 で CSV ができる。

    条件: --pixels 23,24,31 / 16,19,23,24,31,32 / 省略 の 3 通り。
    期待: 終了コードが 0 で、--out のファイルができている。
    """
    proc, out, _ = result
    assert proc.returncode == 0, proc.stderr
    assert out.is_file()


def test_header_ascii_and_newline(result):
    """CSV のヘッダと文字・改行の形式。

    期待:
        - 1 行目のヘッダが HEADER と同じ。
        - ファイルが ASCII の文字だけでできている(日本語・全角文字がない)。
        - 改行が "\\n" だけ("\\r" を含まない)。
    """
    _, out, _ = result
    data = out.read_bytes()
    assert data.isascii(), "CSV must contain ASCII characters only"
    assert b"\r" not in data, "line endings must be '\\n', not '\\r\\n'"
    header, _ = read_rows(out)
    assert header == HEADER


def test_neurons_have_one_rf_and_one_rk(result):
    """ニューロンの名前と、Rf・Rk の行の数。

    期待:
        - neuron 列は h0_0・h0_1・out だけで、この順に並ぶ。
        - 各ニューロンに input が "Rf" の行と "Rk" の行がちょうど 1 行ずつある。
    """
    _, out, _ = result
    _, rows = read_rows(out)
    neurons = [row["neuron"] for row in rows]
    assert list(dict.fromkeys(neurons)) == NEURONS
    for neuron in NEURONS:
        inputs = [row["input"] for row in rows if row["neuron"] == neuron]
        assert inputs.count("Rf") == 1, neuron
        assert inputs.count("Rk") == 1, neuron


def test_pixel_rows_match_selected_pixels(result):
    """画素の行が、指定した画素とちょうど一致する。

    期待:
        - h0_0・h0_1 のそれぞれに、指定した画素の行が 1 行ずつある(多くも少なくもない。
          開放の画素も "open" の行として残る)。省略時は 49 画素。
        - pixel_row・pixel_col が、画素の番号 k の (k // 7, k % 7) になっている。
        - out には画素の行がない。
    """
    _, out, expected_pixels = result
    _, rows = read_rows(out)
    for neuron in ["h0_0", "h0_1"]:
        pixel_rows = [r for r in rows if r["neuron"] == neuron and r["input"].startswith("px")]
        pixels = [int(r["input"][2:]) for r in pixel_rows]
        assert sorted(pixels) == expected_pixels, neuron
        for r, k in zip(pixel_rows, pixels):
            assert (r["pixel_row"], r["pixel_col"]) == (str(k // 7), str(k % 7)), r["input"]
    assert not [r for r in rows if r["neuron"] == "out" and r["input"].startswith("px")]


def test_sides_and_stock_values(result):
    """つなぐ側と、抵抗値が手持ちの値かどうか。

    期待:
        - side が "+"・"-"・"open"・"feedback" のどれか。
        - "open" 以外の行の R_kohm が、手持ちの 22 種類のどれか。
        - "open" の行の R_kohm は空欄。
    """
    _, out, _ = result
    _, rows = read_rows(out)
    for row in rows:
        where = f"{row['neuron']} {row['input']}"
        assert row["side"] in SIDES, where
        if row["side"] == "open":
            assert row["R_kohm"] == "", where
        else:
            assert float(row["R_kohm"]) in STOCK_KOHM, where


@pytest.mark.parametrize("pixels", ["49", "-1", "23,23", "a"])
def test_invalid_pixels_exit_with_error(pixels, tmp_path):
    """--pixels に不正な値を与えると、エラーで終了する。

    条件: 範囲外(49、-1)・重複(23,23)・数字でない(a)。
    期待:
        - 終了コードが 0 以外。
        - 標準エラー出力にメッセージがある。Python のトレースバック(Traceback)ではない。
        - CSV を作らない。
    """
    out = tmp_path / "resistors.csv"
    proc = run_main("--weights", str(WEIGHTS), f"--pixels={pixels}", "--out", str(out))
    assert proc.returncode != 0
    assert proc.stderr.strip(), "an error message is expected on stderr"
    assert "Traceback" not in proc.stderr, proc.stderr
    assert not out.exists()
