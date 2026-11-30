"""講師用の追加のテスト(学生には配布しない)。

テスト対象: src/weights_io.py・src/classifier.py と、nn_core の恒等関数での順伝播

- 配布の重み(tests/data/model_weights.npz)を読み込むと、テスト用の正解率が 98.1 %
  (2,115 枚中 2,075 枚)になること。重みの向きの変換と、identity での順伝播の確認。
- 書き出し → 読み込みで重みが変わらないこと。
- one-hot と正解率の手計算の例。
"""

import csv
from pathlib import Path

import numpy as np
import pytest
from classifier import accuracy, one_hot, predict_classes
from mnist_data import load_dataset
from nn_core import MLP
from predict import build_mlp, load_testvecs, predict_rows
from weights_io import arrays_to_weights, load_weights, save_weights, weights_to_arrays

DISTRIBUTED_WEIGHTS = Path(__file__).resolve().parents[1] / "data" / "model_weights.npz"
DISTRIBUTED_CORRECT = 2075  # 配布の重みで正解するテスト用の画像の枚数(2,115 枚中、0.9811)


def make_mlp(seed=0):
    return MLP(
        [49, 2, 2],
        seed=seed,
        activation="relu",
        output_activation="identity",
        loss="softmax_cross_entropy",
    )


def test_distributed_weights_accuracy(mnist_path):
    """配布の重みを読み込むと、テスト用の正解率が 2075 / 2115 = 0.9811 になる。

    条件: load_weights で配布の重みを読み、[49, 2, 2](ReLU / identity)の MLP に set_weights して、
        テスト用の '0' と '1' を predict する。
    期待: 正解は 2,075 枚(正解率 0.9811、許容誤差 abs=1e-4)。
    """
    # Arrange
    _, _, x_test, y_test = load_dataset(mnist_path)
    mlp = make_mlp()

    # Act
    mlp.set_weights(load_weights(DISTRIBUTED_WEIGHTS))
    outputs = mlp.predict(x_test)

    # Assert
    assert int(np.sum(predict_classes(outputs) == y_test)) == DISTRIBUTED_CORRECT
    assert accuracy(outputs, y_test) == pytest.approx(0.9811, abs=1e-4)


def test_distributed_weights_orientation():
    """配布の重みを読み込むと、nn_core の形 (ニューロン数, 入力の数) に転置される。

    条件: load_weights で配布の重みを読み、npz の配列と比べる。
    期待: 1 層目の W は shape (2, 49) で npz の layer_0_weights を転置したもの、
        2 層目の W は layer_1_weights を転置したもの。バイアスはそのまま(float64)。
    """
    # Act
    params = load_weights(DISTRIBUTED_WEIGHTS)

    # Assert
    with np.load(DISTRIBUTED_WEIGHTS) as data:
        assert len(params) == 2
        (W0, b0), (W1, b1) = params
        assert W0.shape == (2, 49)
        np.testing.assert_array_equal(W0, data["layer_0_weights"].T)
        np.testing.assert_array_equal(b0, data["layer_0_bias"])
        np.testing.assert_array_equal(W1, data["layer_1_weights"].T)
        np.testing.assert_array_equal(b1, data["layer_1_bias"])
        assert W0.dtype == np.float64


def test_save_and_load_round_trip(tmp_path):
    """書き出して読み込むと、重みは変わらない(float32 に丸めた値と一致する)。

    条件: シード 3 の MLP の重みを save_weights で書き出し、load_weights で読み込む。
    期待:
        - npz のキーと形が配布の重みと同じで、dtype は float32。
        - 読み込んだ重みが、元の重みを float32 に丸めた値と完全に一致する。
        - 読み込んだ重みを set_weights した MLP の get_weights も同じ。
    """
    # Arrange
    original = make_mlp(seed=3).get_weights()
    path = tmp_path / "w.npz"

    # Act
    save_weights(original, path)
    loaded = load_weights(path)
    mlp = make_mlp(seed=99)
    mlp.set_weights(loaded)

    # Assert
    with np.load(path) as saved, np.load(DISTRIBUTED_WEIGHTS) as distributed:
        assert sorted(saved.files) == sorted(distributed.files)
        for key in distributed.files:
            assert saved[key].shape == distributed[key].shape, key
            assert saved[key].dtype == np.float32, key
    for (W, b), (W_loaded, b_loaded), (W_set, b_set) in zip(original, loaded, mlp.get_weights()):
        np.testing.assert_array_equal(W_loaded, W.astype(np.float32))
        np.testing.assert_array_equal(b_loaded, b.astype(np.float32))
        np.testing.assert_array_equal(W_set, W_loaded)
        np.testing.assert_array_equal(b_set, b_loaded)


def test_distributed_weights_survive_round_trip(tmp_path):
    """配布の重みを読み込んで書き出すと、元の npz と同じ配列になる。

    条件: load_weights → save_weights の順に通す。
    期待: 4 つのキーの配列が、配布の重みと完全に一致する(float32)。
    """
    path = tmp_path / "copy.npz"
    save_weights(load_weights(DISTRIBUTED_WEIGHTS), path)
    with np.load(path) as copy, np.load(DISTRIBUTED_WEIGHTS) as distributed:
        for key in distributed.files:
            np.testing.assert_array_equal(copy[key], distributed[key])
            assert copy[key].dtype == distributed[key].dtype


def test_save_weights_keeps_given_file_name(tmp_path):
    """拡張子が .npz でないパスを与えても、そのファイル名で書き出す。

    条件: save_weights に tmp_path / "weights.bin" を与える。
    期待: weights.bin ができる(np.savez にパスで渡すと weights.bin.npz になってしまう)。
    """
    path = tmp_path / "weights.bin"
    save_weights(make_mlp().get_weights(), path)
    assert path.is_file()
    assert not (tmp_path / "weights.bin.npz").exists()


def test_weights_to_arrays_transposes():
    """weights_to_arrays は W を転置し、arrays_to_weights で元に戻る。

    条件: W0 = [[1, 2, 3], [4, 5, 6]](2 ニューロン × 3 入力)、b0 = [0.5, -0.5] の 1 層を与える。
    期待: layer_0_weights は [[1, 4], [2, 5], [3, 6]](shape (3, 2))、float32。
        arrays_to_weights で戻すと元の W0・b0 になる。
    """
    W0 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b0 = np.array([0.5, -0.5])

    arrays = weights_to_arrays([(W0, b0)])
    ((W_back, b_back),) = arrays_to_weights(arrays)

    assert sorted(arrays) == ["layer_0_bias", "layer_0_weights"]
    np.testing.assert_array_equal(arrays["layer_0_weights"], [[1, 4], [2, 5], [3, 6]])
    assert arrays["layer_0_weights"].dtype == np.float32
    np.testing.assert_array_equal(W_back, W0)
    np.testing.assert_array_equal(b_back, b0)


def test_arrays_to_weights_rejects_incomplete():
    """重みかバイアスの片方しかないときは ValueError。

    条件: layer_0_weights だけを持つ辞書と、空の辞書を与える。
    期待: どちらも ValueError を送出する。
    """
    with pytest.raises(ValueError):
        arrays_to_weights({"layer_0_weights": np.zeros((49, 2))})
    with pytest.raises(ValueError):
        arrays_to_weights({})


def test_one_hot():
    """ラベル → one-hot の行列。

    条件: ラベル [1, 0, 1] とクラス数 2、ラベル [2, 0] とクラス数 3 を与える。
    期待: [[0, 1], [1, 0], [0, 1]] と [[0, 0, 1], [1, 0, 0]](float)。
    """
    np.testing.assert_array_equal(one_hot([1, 0, 1], 2), [[0, 1], [1, 0], [0, 1]])
    out = one_hot(np.array([2, 0]), 3)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, [[0, 0, 1], [1, 0, 0]])


def test_accuracy_uses_larger_output():
    """正解率は、出力の大きい方をクラスとして数える。

    条件: 出力 [[0.2, 1.5], [3.0, -1.0], [0.0, 0.1], [-2.0, -3.0]]、正解 [1, 1, 1, 0]。
    期待: 判定は [1, 0, 1, 0] なので、正解率 0.75(許容誤差 abs=1e-12)。
    """
    outputs = np.array([[0.2, 1.5], [3.0, -1.0], [0.0, 0.1], [-2.0, -3.0]])
    assert predict_classes(outputs).tolist() == [1, 0, 1, 0]
    assert accuracy(outputs, np.array([1, 1, 1, 0])) == pytest.approx(0.75, abs=1e-12)


KEY_DIR = Path(__file__).resolve().parents[1] / "data" / "key"
# (テストベクタ, key, key の列, --pixels)
KEY_CASES = [
    ("cp1_3in_8patterns.csv", "cp1_3in_8patterns_key.csv", "pred_3px_distributed", [23, 24, 31]),
    ("cp2_7x7_0.csv", "cp2_7x7_0_key.csv", "pred_3px_distributed", [23, 24, 31]),
    ("cp2_7x7_0.csv", "cp2_7x7_0_key.csv", "pred_6px_distributed", [16, 19, 23, 24, 31, 32]),
    ("cp2_7x7_0.csv", "cp2_7x7_0_key.csv", "pred_49px", None),
    ("cp2_7x7_1.csv", "cp2_7x7_1_key.csv", "pred_3px_distributed", [23, 24, 31]),
    ("cp2_7x7_1.csv", "cp2_7x7_1_key.csv", "pred_6px_distributed", [16, 19, 23, 24, 31, 32]),
    ("cp2_7x7_1.csv", "cp2_7x7_1_key.csv", "pred_49px", None),
]


@pytest.mark.parametrize(
    "vecs_name, key_name, column, pixels", KEY_CASES, ids=[f"{c[0]}-{c[2]}" for c in KEY_CASES]
)
def test_predict_matches_key_files(vecs_name, key_name, column, pixels):
    """predict.py の判定が、mlp_test_vectors.zip の key の配布の重みの列と一致する。

    条件: tests/data/ のテストベクタと tests/data/key/ の key(git には入れない。zip から置く)で、
        配布の重みと key の列に対応する --pixels で推論する。ファイルがなければスキップ。
    期待: 判定が key の列と一致する。x2x3x4 の列がある key では、3 画素の bits とも一致する。
    """
    # Arrange
    vecs_path = Path(__file__).resolve().parents[1] / "data" / vecs_name
    key_path = KEY_DIR / key_name
    if not (vecs_path.is_file() and key_path.is_file()):
        pytest.skip(f"{vecs_path.name} または key/{key_name} がないためスキップします")
    with open(key_path, newline="", encoding="ascii") as f:
        key = list(csv.DictReader(f))
    mlp = build_mlp(DISTRIBUTED_WEIGHTS, pixels)

    # Act
    rows = predict_rows(mlp, load_testvecs(vecs_path), pixels)

    # Assert
    assert [r["id"] for r in rows] == [int(k["id"]) for k in key]
    assert [r["pred"] for r in rows] == [int(k[column]) for k in key]
    if pixels == [23, 24, 31]:
        assert [r["bits"] for r in rows] == [k["x2x3x4"] for k in key]
