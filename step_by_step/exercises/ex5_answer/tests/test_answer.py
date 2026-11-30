"""講師用の追加のテスト(学生には配布しない)。

テスト対象: src/main.py・src/masking.py と、再学習した重みを使うツール(predict.py、ex3)

- マスクを作る関数と、初期値の枝刈りの手計算の例。
- 既定値(配布の重み、学習率 0.001、5 エポック)で、3 入力・6 入力のエポックごとのテスト用の正解率が
  指示書の値(3 入力: 1667 → 1994 → 以後同じ、6 入力: 2007 → 2005 → 2017 → 以後同じ)になること。
- 乱数の初期値(--weights なし、シード 0)からの正解率(README の 4.4 の値)。
- 3 入力で再学習した重みの、8 パターン・ key の pred_3px_retrained との一致。
- 再学習した重みを ex3 の解答(../ex3_answer)で抵抗値の表にできること。
"""

import csv
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from masking import input_weight_mask, prune_input_weights
from predict import build_mlp, load_testvecs, predict_rows

EX_DIR = Path(__file__).resolve().parent.parent
MAIN = EX_DIR / "src" / "main.py"
DATA_DIR = Path(__file__).resolve().parent / "data"
KEY_DIR = DATA_DIR / "key"
EX3_MAIN = EX_DIR.parent / "ex3_answer" / "src" / "main.py"
NUM_TEST = 2115

PIXELS_3IN = [23, 24, 31]
PIXELS_6IN = [16, 19, 23, 24, 31, 32]

EPOCH_LINE = re.compile(r"^Epoch\s+(\d+)/\d+\b.*?test_acc:\s*([0-9.]+)", re.MULTILINE)

# (名前, --weights を使うか, --pixels, エポック 0〜5 のテスト用の正解の枚数)
RUNS = {
    "distributed-3in": (True, PIXELS_3IN, [1667, 1994, 1994, 1994, 1994, 1994]),
    "distributed-6in": (True, PIXELS_6IN, [2007, 2005, 2017, 2017, 2017, 2017]),
    "random-3in": (False, PIXELS_3IN, [980, 1994, 1994, 1994, 1994, 1994]),
    "random-6in": (False, PIXELS_6IN, [956, 2002, 2005, 2005, 2005, 2017]),
}


@pytest.fixture(scope="module")
def runs(mnist_path, distributed_weights, tmp_path_factory):
    """RUNS の各設定で main.py を既定値(学習率 0.001、5 エポック)で実行する。

    戻り値: {名前: (標準出力, 書き出した npz のパス)}
    """
    out_dir = tmp_path_factory.mktemp("runs")
    results = {}
    for name, (use_weights, pixels, _) in RUNS.items():
        out = out_dir / f"{name}.npz"
        args = ["--data", str(mnist_path), "--pixels", ",".join(map(str, pixels))]
        if use_weights:
            args += ["--weights", str(distributed_weights)]
        proc = subprocess.run(
            [sys.executable, str(MAIN), *args, "--out", str(out)],
            cwd=EX_DIR,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert proc.returncode == 0, proc.stderr
        results[name] = (proc.stdout, out)
    return results


# ---------------------------------------------------------------- masking.py


def test_input_weight_mask_columns():
    """input_weight_mask は、使う画素の列だけが 1 の (2, 49) の配列を返す。

    条件: pixels = [23, 24, 31]。
    期待: shape (2, 49)、float。列 23・24・31 は 2 行とも 1、ほかは 0。合計は 6。
    """
    mask = input_weight_mask(PIXELS_3IN)
    assert mask.shape == (2, 49)
    assert mask.dtype == np.float64
    np.testing.assert_array_equal(mask[:, PIXELS_3IN], np.ones((2, 3)))
    assert mask.sum() == 6


def test_input_weight_mask_small_example_and_none():
    """手計算の例と、pixels = None(全画素)。

    期待: input_weight_mask([1, 3], 2, 4) → [[0, 1, 0, 1], [0, 1, 0, 1]]。
        input_weight_mask(None) → すべて 1 の (2, 49)。
    """
    np.testing.assert_array_equal(input_weight_mask([1, 3], 2, 4), [[0, 1, 0, 1], [0, 1, 0, 1]])
    np.testing.assert_array_equal(input_weight_mask(None), np.ones((2, 49)))


def test_prune_input_weights():
    """prune_input_weights は 1 層目の重みだけを W × mask にし、引数を書き換えない。

    条件: 1 層目 W = [[1, 2, 3], [4, 5, 6]]、b = [0.5, -0.5]、2 層目 W = [[1, -1], [2, -2]]、
        b = [0.1, 0.2]、mask = [[0, 1, 0], [0, 1, 0]]。
    期待: 1 層目 W は [[0, 2, 0], [0, 5, 0]]、バイアスと 2 層目はそのまま。
        元の params は変わらない。
        mask の形が違えば ValueError。
    """
    W0 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    params = [(W0, np.array([0.5, -0.5])), (np.array([[1.0, -1.0], [2.0, -2.0]]), [0.1, 0.2])]
    mask = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])

    (W0_p, b0_p), (W1_p, b1_p) = prune_input_weights(params, mask)

    np.testing.assert_array_equal(W0_p, [[0, 2, 0], [0, 5, 0]])
    np.testing.assert_array_equal(b0_p, [0.5, -0.5])
    np.testing.assert_array_equal(W1_p, [[1, -1], [2, -2]])
    np.testing.assert_array_equal(b1_p, [0.1, 0.2])
    np.testing.assert_array_equal(W0, [[1, 2, 3], [4, 5, 6]])
    with pytest.raises(ValueError):
        prune_input_weights(params, mask.T)


# ---------------------------------------------------------------- 正解率の推移


@pytest.mark.parametrize("name", list(RUNS))
def test_accuracy_per_epoch(runs, name):
    """既定値(学習率 0.001、5 エポック)で、エポック 0〜5 のテスト用の正解率が RUNS の値になる。

    期待: 表示した "Epoch  k/5 ... test_acc" が、RUNS の枚数 / 2115 と一致する
        (表示は 4 桁なので abs=1e-4)。
        最後の "Test accuracy" はエポック 5 と同じ。
    """
    stdout, _ = runs[name]
    expected = RUNS[name][2]
    printed = {int(e): float(a) for e, a in EPOCH_LINE.findall(stdout)}
    assert sorted(printed) == list(range(len(expected)))
    for epoch, correct in enumerate(expected):
        assert printed[epoch] == pytest.approx(correct / NUM_TEST, abs=1e-4), f"epoch {epoch}"
    assert f"Test accuracy: {expected[-1] / NUM_TEST:.4f} ({expected[-1]}/{NUM_TEST})" in stdout


@pytest.mark.parametrize("name", list(RUNS))
def test_retrained_weights_keep_unused_pixels_zero(runs, name):
    """5 エポックの後も、使わない画素の入力層の重みはちょうど 0。"""
    _, out = runs[name]
    pixels = RUNS[name][1]
    with np.load(out) as data:
        assert np.count_nonzero(np.delete(data["layer_0_weights"], pixels, axis=0)) == 0


# ---------------------------------------------------------------- predict.py と key


def test_retrained_3in_changes_four_of_eight_patterns(runs, distributed_weights):
    """3 入力で再学習した重みでは、8 パターンのうち 000・110・111・101 の判定が '1' → '0' に変わる。

    条件: cp1_3in_8patterns.csv(000, 001, 011, 010, 110, 111, 101, 100 の順)を、
        配布の重みと再学習した重みで --pixels 23,24,31 として推論する。
    期待: 配布の重みは [1, 1, 1, 1, 1, 1, 1, 0]、再学習した重みは [0, 1, 1, 1, 0, 0, 0, 0]。
    """
    vecs_path = DATA_DIR / "cp1_3in_8patterns.csv"
    if not vecs_path.is_file():
        pytest.skip(f"{vecs_path.name} がないためスキップします")
    vectors = load_testvecs(vecs_path)
    _, retrained = runs["distributed-3in"]

    before = predict_rows(build_mlp(distributed_weights, PIXELS_3IN), vectors, PIXELS_3IN)
    after = predict_rows(build_mlp(retrained, PIXELS_3IN), vectors, PIXELS_3IN)

    assert [r["bits"] for r in after] == ["000", "001", "011", "010", "110", "111", "101", "100"]
    assert [r["pred"] for r in before] == [1, 1, 1, 1, 1, 1, 1, 0]
    assert [r["pred"] for r in after] == [0, 1, 1, 1, 0, 0, 0, 0]
    changed = {b["bits"] for b, a in zip(before, after) if b["pred"] != a["pred"]}
    assert changed == {"000", "110", "111", "101"}


@pytest.mark.parametrize(
    "vecs_name, key_name",
    [
        ("cp2-1_3in_7patterns.csv", "cp2-1_3in_7patterns_key.csv"),
        ("cp2_7x7_0.csv", "cp2_7x7_0_key.csv"),
        ("cp2_7x7_1.csv", "cp2_7x7_1_key.csv"),
    ],
)
def test_retrained_3in_matches_key(runs, vecs_name, key_name):
    """3 入力で再学習した重みの判定が、key の pred_3px_retrained と一致する。

    条件: tests/data/ のテストベクタと tests/data/key/ の key(git には入れない。zip から置く)。
        ファイルがなければスキップ。
    """
    vecs_path, key_path = DATA_DIR / vecs_name, KEY_DIR / key_name
    if not (vecs_path.is_file() and key_path.is_file()):
        pytest.skip(f"{vecs_name} または key/{key_name} がないためスキップします")
    with open(key_path, newline="", encoding="ascii") as f:
        key = list(csv.DictReader(f))
    _, retrained = runs["distributed-3in"]

    rows = predict_rows(build_mlp(retrained, PIXELS_3IN), load_testvecs(vecs_path), PIXELS_3IN)

    assert [r["id"] for r in rows] == [int(k["id"]) for k in key]
    assert [r["pred"] for r in rows] == [int(k["pred_3px_retrained"]) for k in key]


# ---------------------------------------------------------------- ex3 への受け渡し


@pytest.mark.parametrize("name", ["distributed-3in", "distributed-6in"])
def test_ex3_converts_retrained_weights(runs, name, tmp_path):
    """再学習した重みを、ex3 の解答(../ex3_answer/src/main.py)に同じ --pixels で渡すと表ができる。

    条件: ../ex3_answer がなければスキップ。
    期待: 終了コード 0。表の入力層の行(layer 0、input が px で始まる行)は、--pixels の画素だけ。
    """
    if not EX3_MAIN.is_file():
        pytest.skip(f"{EX3_MAIN} がないためスキップします")
    _, weights = runs[name]
    pixels = RUNS[name][1]
    out = tmp_path / "resistors.csv"

    proc = subprocess.run(
        [
            sys.executable,
            str(EX3_MAIN),
            "--weights",
            str(weights),
            "--pixels",
            ",".join(map(str, pixels)),
            "--out",
            str(out),
        ],
        cwd=EX3_MAIN.parent.parent,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert proc.returncode == 0, proc.stderr
    with open(out, newline="", encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    inputs = {r["input"] for r in rows if r["layer"] == "0" and r["input"].startswith("px")}
    assert inputs == {f"px{p}" for p in pixels}
