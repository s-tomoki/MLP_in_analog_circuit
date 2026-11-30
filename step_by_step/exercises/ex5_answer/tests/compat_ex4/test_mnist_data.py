"""講師が用意したデータの部品のテスト(参照用。学生は変更しなくてよい)。

テスト対象: src/mnist_data.py(load_mnist・select_classes・preprocess・load_dataset)

小さな画像を作って確かめるテストと、実際の mnist.npz を読むテストがある。
mnist.npz がないときは、後者だけをスキップする。
"""

import numpy as np
import pytest
from mnist_data import NUM_PIXELS, load_dataset, load_mnist, preprocess, select_classes

NUM_TRAIN_01 = 12665  # 学習用の '0' と '1' の件数
NUM_TEST_01 = 2115  # テスト用の '0' と '1' の件数


def image_with_block(row, col, value=255, count=16):
    """28×28 の黒い画像で、7×7 の (row, col) に当たるブロックの先頭 count 画素を value にする。"""
    image = np.zeros((28, 28), dtype=np.uint8)
    block = np.zeros(16, dtype=np.uint8)
    block[:count] = value
    image[4 * row : 4 * row + 4, 4 * col : 4 * col + 4] = block.reshape(4, 4)
    return image


@pytest.mark.parametrize("row, col", [(0, 0), (1, 2), (2, 5), (6, 6)])
def test_preprocess_pixel_order_is_row_major(row, col):
    """縮小した画素は行優先に並ぶ(画素 k は (行, 列) = (k // 7, k % 7))。

    条件: 7×7 の (row, col) に当たる 4×4 ブロックだけが白(255)の画像を 1 枚与える。
    期待: shape (1, 49) の float の配列で、row × 7 + col 番目だけが 1.0、ほかは 0.0。
    """
    # Arrange
    images = image_with_block(row, col)[np.newaxis]

    # Act
    x = preprocess(images)

    # Assert
    expected = np.zeros((1, NUM_PIXELS))
    expected[0, row * 7 + col] = 1.0
    assert x.shape == (1, NUM_PIXELS)
    assert x.dtype == np.float64
    np.testing.assert_array_equal(x, expected)


@pytest.mark.parametrize("count, expected", [(7, 0.0), (8, 0.0), (9, 1.0), (16, 1.0)])
def test_preprocess_threshold_is_strictly_greater_than_half(count, expected):
    """4×4 の平均が 0.5 より大きいときだけ 1 にする(0.5 ちょうどは 0)。

    条件: (3, 3) のブロックのうち count 画素だけを白(255)にする(平均は count / 16)。
    期待: 画素 24 が、count = 7・8(平均 0.4375・0.5)では 0、9・16 では 1。
    """
    # Act
    x = preprocess(image_with_block(3, 3, count=count)[np.newaxis])

    # Assert
    assert x[0, 24] == expected


def test_preprocess_scales_by_255():
    """画素の値を 255 で割ってから平均する。

    条件: (0, 0) のブロックの 16 画素がすべて 128(128 / 255 ≈ 0.502)の画像と、
        すべて 127(≈ 0.498)の画像を与える。
    期待: 128 の画像は画素 0 が 1、127 の画像は 0。
    """
    # Arrange
    images = np.stack([image_with_block(0, 0, value=128), image_with_block(0, 0, value=127)])

    # Act
    x = preprocess(images)

    # Assert
    assert x[:, 0].tolist() == [1.0, 0.0]


def test_select_classes_keeps_order_and_relabels():
    """指定した数字だけを元の順番のまま取り出し、ラベルを classes の中の位置にする。

    条件: ラベル [3, 0, 1, 7, 1] の 5 枚(画像の値は番号)に、classes = (0, 1) と (7, 3) を与える。
    期待:
        - (0, 1): 画像 1・2・4 番目、ラベル [0, 1, 1]
        - (7, 3): 画像 0・3 番目、ラベル [1, 0](7 → 0、3 → 1)
    """
    # Arrange
    images = np.arange(5).reshape(5, 1)
    labels = np.array([3, 0, 1, 7, 1])

    # Act
    x01, y01 = select_classes(images, labels, (0, 1))
    x73, y73 = select_classes(images, labels, (7, 3))

    # Assert
    assert x01[:, 0].tolist() == [1, 2, 4]
    assert y01.tolist() == [0, 1, 1]
    assert x73[:, 0].tolist() == [0, 3]
    assert y73.tolist() == [1, 0]


def test_load_mnist_missing_file_raises(tmp_path):
    """ファイルがないときは FileNotFoundError(OSError の一種)を送出する。

    条件: 存在しないパスを与える。
    期待: FileNotFoundError が送出され、メッセージにパスが含まれる。
    """
    path = tmp_path / "missing.npz"
    with pytest.raises(FileNotFoundError, match="missing.npz"):
        load_mnist(path)


def test_load_mnist_rejects_missing_keys(tmp_path):
    """キーが足りない npz は ValueError。

    条件: x_train と y_train だけを持つ npz を与える。
    期待: ValueError が送出される。
    """
    path = tmp_path / "partial.npz"
    np.savez(path, x_train=np.zeros((1, 28, 28), np.uint8), y_train=np.zeros(1, np.uint8))
    with pytest.raises(ValueError):
        load_mnist(path)


def test_load_mnist_shapes(mnist_path):
    """mnist.npz の件数・形・型。

    条件: 実際の mnist.npz を load_mnist で読む。
    期待: 学習用 60,000 件・テスト用 10,000 件、画像は 28×28 の uint8、ラベルは 0〜9。
    """
    x_train, y_train, x_test, y_test = load_mnist(mnist_path)
    assert x_train.shape == (60000, 28, 28)
    assert x_test.shape == (10000, 28, 28)
    assert x_train.dtype == np.uint8
    assert y_train.shape == (60000,)
    assert y_test.shape == (10000,)
    assert set(np.unique(y_train).tolist()) == set(range(10))


def test_load_dataset_01(mnist_path):
    """'0' と '1' だけにして前処理した結果。

    条件: 実際の mnist.npz を load_dataset で読む(classes は既定の (0, 1))。
    期待:
        - 学習用 12,665 件、テスト用 2,115 件。
        - x_* は shape (N, 49) の float で、値は 0.0 か 1.0 だけ。
        - y_* は 0 か 1 だけで、両方を含む。
    """
    x_train, y_train, x_test, y_test = load_dataset(mnist_path)
    assert x_train.shape == (NUM_TRAIN_01, NUM_PIXELS)
    assert x_test.shape == (NUM_TEST_01, NUM_PIXELS)
    assert y_train.shape == (NUM_TRAIN_01,)
    assert y_test.shape == (NUM_TEST_01,)
    for x in (x_train, x_test):
        assert x.dtype == np.float64
        assert set(np.unique(x).tolist()) == {0.0, 1.0}
    for y in (y_train, y_test):
        assert set(np.unique(y).tolist()) == {0, 1}
