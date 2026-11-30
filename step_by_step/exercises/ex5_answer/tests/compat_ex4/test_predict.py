"""推論ツール predict.py のテスト(用意した部品のテスト。変更しなくてよい)。

テスト対象: src/predict.py(コマンドラインは subprocess で、関数は import して確かめる)

配布の重み(tests/data/model_weights.npz)と、Pico 用のテストベクタ(tests/data/*.csv)を使う。
テストベクタがないときは、それを使うテストだけをスキップする。
predict.py は nn_core の恒等関数(段階 1)を使うので、段階 1 を終えてから実行する。
"""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from predict import COLUMNS, build_mlp, load_testvecs, predict_rows
from weights_io import save_weights

EX_DIR = Path(__file__).resolve().parents[2]
PREDICT = EX_DIR / "src" / "predict.py"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
WEIGHTS = DATA_DIR / "model_weights.npz"

PIXELS_3 = "23,24,31"  # x2 x3 x4
PIXELS_6 = "16,19,23,24,31,32"  # x0〜x5

# 配布の重みで推論したときの判定(mlp_test_vectors.zip の key/ の値)
CP1_BITS = ["000", "001", "011", "010", "110", "111", "101", "100"]
CP1_PRED_3PX = [1, 1, 1, 1, 1, 1, 1, 0]  # key/cp1_3in_8patterns_key.csv の pred_3px_distributed
CP2_PRED_6PX = {  # key/cp2_7x7_*_key.csv の pred_6px_distributed
    "cp2_7x7_0.csv": [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
    "cp2_7x7_1.csv": [1] * 20,
}
CP2_PRED_49PX = {  # key/cp2_7x7_*_key.csv の pred_49px
    "cp2_7x7_0.csv": [0, 0, 0, 0, 0, 0, 0, 1] + [0] * 12,
    "cp2_7x7_1.csv": [1] * 18 + [0, 0],
}


def run_predict(*args):
    """src/predict.py を課題のディレクトリで実行し、CompletedProcess を返す。"""
    return subprocess.run(
        [sys.executable, str(PREDICT), *args],
        cwd=EX_DIR,
        capture_output=True,
        text=True,
        timeout=60,
    )


def find_testvecs(name):
    """tests/data/ のテストベクタのパス。なければ、そのテストをスキップする。"""
    path = DATA_DIR / name
    if not path.is_file():
        pytest.skip(f"{path} がないためスキップします(README の「推論ツール」を参照)")
    return path


def read_csv(path):
    """--out の CSV を読み、(ヘッダ, 行の辞書のリスト) を返す。"""
    with open(path, newline="", encoding="ascii") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def write_vectors(path, lines):
    """テスト用の CSV を書く(lines は 1 行ずつの文字列。改行は \\n)。"""
    path.write_text("".join(line + "\n" for line in lines), encoding="ascii")
    return path


def vector_line(ones=()):
    """ones の画素だけが 1 の、49 列の CSV の 1 行。"""
    return ",".join("1" if i in ones else "0" for i in range(49))


def test_cp1_3in_with_distributed_weights(tmp_path):
    """配布の重みと 3 画素で、CP1 の 8 パターンの判定が key と一致する。

    条件: --weights 配布の重み、--pixels 23,24,31、--testvecs cp1_3in_8patterns.csv、--out を指定。
    期待:
        - 終了コード 0。CSV のヘッダは COLUMNS、ASCII だけ。
        - id は 1〜8、bits は x2x3x4 の CP1_BITS の順。
        - pred が上から 1, 1, 1, 1, 1, 1, 1, 0(ID 8 = パターン 100 だけ '0')。
        - 標準出力の最後の行に件数(8 件、'0' が 1 件、'1' が 7 件)。
    """
    # Arrange
    vecs = find_testvecs("cp1_3in_8patterns.csv")
    out = tmp_path / "pred.csv"

    # Act
    proc = run_predict(
        "--weights", str(WEIGHTS), "--pixels", PIXELS_3, "--testvecs", str(vecs), "--out", str(out)
    )

    # Assert
    assert proc.returncode == 0, proc.stderr
    assert out.read_bytes().isascii()
    header, rows = read_csv(out)
    assert header == COLUMNS
    assert [int(r["id"]) for r in rows] == list(range(1, 9))
    assert [r["bits"] for r in rows] == CP1_BITS
    assert [int(r["pred"]) for r in rows] == CP1_PRED_3PX
    assert "Total: 8 vectors  pred 0: 1  pred 1: 7" in proc.stdout


@pytest.mark.parametrize("name", sorted(CP2_PRED_6PX))
def test_cp2_6in_with_distributed_weights(name, tmp_path):
    """配布の重みと 6 画素で、CP2 の 7×7 パターンの判定が key の pred_6px_distributed と一致する。

    条件: --pixels 16,19,23,24,31,32、--testvecs cp2_7x7_0.csv / cp2_7x7_1.csv。
    期待: pred が CP2_PRED_6PX と一致する。bits は 6 文字の 0 / 1。
    """
    # Arrange
    vecs = find_testvecs(name)
    out = tmp_path / "pred.csv"

    # Act
    proc = run_predict(
        "--weights", str(WEIGHTS), "--pixels", PIXELS_6, "--testvecs", str(vecs), "--out", str(out)
    )

    # Assert
    assert proc.returncode == 0, proc.stderr
    _, rows = read_csv(out)
    assert [int(r["pred"]) for r in rows] == CP2_PRED_6PX[name]
    assert all(len(r["bits"]) == 6 and set(r["bits"]) <= {"0", "1"} for r in rows)


@pytest.mark.parametrize("name", sorted(CP2_PRED_49PX))
def test_cp2_all_pixels_with_distributed_weights(name, tmp_path):
    """--pixels なしでは、重みをそのまま使い、判定が key の pred_49px と一致する。

    条件: --pixels を指定せず、--testvecs cp2_7x7_0.csv / cp2_7x7_1.csv。
    期待: pred が CP2_PRED_49PX と一致する。bits は空欄。
    """
    # Arrange
    vecs = find_testvecs(name)
    out = tmp_path / "pred.csv"

    # Act
    proc = run_predict("--weights", str(WEIGHTS), "--testvecs", str(vecs), "--out", str(out))

    # Assert
    assert proc.returncode == 0, proc.stderr
    _, rows = read_csv(out)
    assert [int(r["pred"]) for r in rows] == CP2_PRED_49PX[name]
    assert all(r["bits"] == "" for r in rows)


def test_columns_are_consistent(tmp_path):
    """y・y_volt_ideal・pred が、o0・o1 から仕様どおりに計算されている。

    条件: 配布の重みで、画素 0〜48 をいくつか 1 にした 3 行の CSV を推論する(--out)。
    期待(CSV は小数 6 桁なので、許容誤差 abs=1e-5):
        - y = (o1 - o0) × 0.25、y_volt_ideal = 3.3 × y
        - pred は o1 > o0 なら 1、そうでなければ 0
    """
    # Arrange
    vecs = write_vectors(
        tmp_path / "v.csv", [vector_line(), vector_line({23, 31}), vector_line({24, 30})]
    )
    out = tmp_path / "pred.csv"

    # Act
    proc = run_predict("--weights", str(WEIGHTS), "--testvecs", str(vecs), "--out", str(out))

    # Assert
    assert proc.returncode == 0, proc.stderr
    _, rows = read_csv(out)
    assert len(rows) == 3
    for r in rows:
        o0, o1, y = float(r["o0"]), float(r["o1"]), float(r["y"])
        assert y == pytest.approx((o1 - o0) * 0.25, abs=1e-5)
        assert float(r["y_volt_ideal"]) == pytest.approx(3.3 * y, abs=1e-5)
        assert int(r["pred"]) == (1 if o1 > o0 else 0)


def test_pixels_zero_the_other_input_weights():
    """--pixels を指定すると、ほかの画素の値を変えても出力が変わらない(入力層の重みを 0 にする)。

    条件: 画素 23・24・31 だけを使う MLP(build_mlp)に、使う画素が同じで、使わない画素だけが違う
        2 つのベクタを与える。比べるため、--pixels なしの MLP にも同じ 2 つを与える。
    期待:
        - --pixels ありでは、2 つの o0・o1 が一致する(許容誤差 abs=1e-12)。
        - --pixels なしでは、2 つの出力が違う(使わない画素の重みが効いている)。
    """
    # Arrange
    a = [1 if i in (23, 31) else 0 for i in range(49)]
    b = [1 if i in (23, 31, 10, 17, 38) else 0 for i in range(49)]
    masked = build_mlp(WEIGHTS, [23, 24, 31])
    full = build_mlp(WEIGHTS)

    # Act
    masked_rows = predict_rows(masked, [a, b], [23, 24, 31])
    full_rows = predict_rows(full, [a, b])

    # Assert
    assert masked_rows[0]["o0"] == pytest.approx(masked_rows[1]["o0"], abs=1e-12)
    assert masked_rows[0]["o1"] == pytest.approx(masked_rows[1]["o1"], abs=1e-12)
    assert masked_rows[0]["bits"] == masked_rows[1]["bits"] == "101"
    assert full_rows[0]["o1"] != pytest.approx(full_rows[1]["o1"], abs=1e-6)


def test_tie_is_predicted_as_zero(tmp_path):
    """o1 と o0 が等しいときの判定は 0(o1 > o0 のときだけ 1)。

    条件: 出力層の 2 つのニューロンの重みとバイアスが同じ重み(o0 = o1 になる)を npz に書き、
        画素 23・31 が 1 のベクタを推論する。
    期待: o0 = o1(許容誤差 abs=1e-12)、y = 0、pred = 0。
    """
    # Arrange
    W0 = np.full((2, 49), 0.1)
    W1 = np.array([[0.5, -0.2], [0.5, -0.2]])  # 行 = 出力ニューロン。2 行が同じ
    weights = save_weights([(W0, np.zeros(2)), (W1, np.array([0.3, 0.3]))], tmp_path / "tie.npz")
    mlp = build_mlp(weights)

    # Act
    (row,) = predict_rows(mlp, [[1 if i in (23, 31) else 0 for i in range(49)]])

    # Assert
    assert row["o0"] == pytest.approx(row["o1"], abs=1e-12)
    assert row["y"] == pytest.approx(0.0, abs=1e-12)
    assert row["pred"] == 0


def test_ids_skip_blank_lines_like_pico(tmp_path):
    """id は、空行を飛ばしてベクタだけを 1 から数える(Pico の REPL の [n/N] と同じ)。

    条件: 先頭・途中・末尾に空行(空白だけの行も)があり、改行が \\r\\n の行も混ざった、
        ベクタ 3 行の CSV を読む。
    期待: ベクタは 3 つで、id は 1, 2, 3。順番は CSV の順のまま(2 番目は画素 5 だけが 1)。
    """
    # Arrange
    path = tmp_path / "v.csv"
    path.write_bytes(
        (
            "\n" + vector_line() + "\r\n" + "   \n\n" + vector_line({5}) + "\n"
            "\n" + vector_line({6}) + "\n\n"
        ).encode("ascii")
    )
    mlp = build_mlp(WEIGHTS)

    # Act
    vectors = load_testvecs(path)
    rows = predict_rows(mlp, vectors)

    # Assert
    assert [r["id"] for r in rows] == [1, 2, 3]
    assert vectors[1][5] == 1 and sum(vectors[1]) == 1
    assert vectors[2][6] == 1 and sum(vectors[2]) == 1


@pytest.mark.parametrize(
    "lines, line_no",
    [
        ([vector_line(), ",".join(["0"] * 48)], 2),  # 48 列
        ([vector_line(), "", vector_line() + ",0"], 3),  # 50 列(空行も行番号に数える)
        ([vector_line().replace("0", "2", 1)], 1),  # 0 / 1 以外
        ([vector_line().replace("0", "a", 1)], 1),  # 数字でない
    ],
    ids=["48-columns", "50-columns", "value-2", "not-a-number"],
)
def test_invalid_csv_exits_with_error(lines, line_no, tmp_path):
    """誤った CSV では、行番号つきの英語のメッセージでエラー終了する。

    条件: 列の数が 49 でない行、0 / 1 以外の値がある行を含む CSV を与える。
    期待:
        - 終了コードが 0 以外。標準エラー出力に ":<行番号>:" を含むメッセージがある
          (行番号は空行も数えたファイルの行番号)。
        - Python のトレースバック(Traceback)ではない。--out の CSV を作らない。
    """
    # Arrange
    vecs = write_vectors(tmp_path / "bad.csv", lines)
    out = tmp_path / "pred.csv"

    # Act
    proc = run_predict("--weights", str(WEIGHTS), "--testvecs", str(vecs), "--out", str(out))

    # Assert
    assert proc.returncode != 0
    assert f":{line_no}:" in proc.stderr, proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    assert not out.exists()


@pytest.mark.parametrize("pixels", ["49", "-1", "23,23", "a"])
def test_invalid_pixels_exit_with_error(pixels, tmp_path):
    """--pixels に不正な値を与えると、エラーで終了する(ex3 と同じ規則)。

    条件: 範囲外(49、-1)・重複(23,23)・数字でない(a)。
    期待: 終了コードが 0 以外で、標準エラー出力にメッセージがある(トレースバックではない)。
    """
    vecs = write_vectors(tmp_path / "v.csv", [vector_line()])
    proc = run_predict("--weights", str(WEIGHTS), f"--pixels={pixels}", "--testvecs", str(vecs))
    assert proc.returncode != 0
    assert proc.stderr.strip()
    assert "Traceback" not in proc.stderr, proc.stderr


def test_missing_files_exit_with_error(tmp_path):
    """重みやテストベクタのファイルがないと、エラーで終了する。

    条件: 存在しない --weights と、存在しない --testvecs をそれぞれ与える。
    期待: どちらも終了コードが 0 以外で、トレースバックを出さない。
    """
    vecs = write_vectors(tmp_path / "v.csv", [vector_line()])
    for args in (
        ["--weights", str(tmp_path / "missing.npz"), "--testvecs", str(vecs)],
        ["--weights", str(WEIGHTS), "--testvecs", str(tmp_path / "missing.csv")],
    ):
        proc = run_predict(*args)
        assert proc.returncode != 0
        assert proc.stderr.strip()
        assert "Traceback" not in proc.stderr, proc.stderr
