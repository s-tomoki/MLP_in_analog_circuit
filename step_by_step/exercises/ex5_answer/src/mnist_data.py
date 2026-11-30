"""MNIST の読み込みと前処理(講師が用意した部品。変更しなくてよい)。

28×28 の画像を 4×4 画素ずつ平均して 7×7 にし、0.5 より大きい画素を 1 にする(二値化)。
画素は行優先に並べ、画素 k は (行, 列) = (k // 7, k % 7)。回路の入力・ex3 の画素の番号と同じ。

例:
    x_train, y_train, x_test, y_test = load_dataset("mnist.npz")
    # x_*: shape (N, 49) の 0.0 / 1.0、y_*: shape (N,) のラベル(クラス '0' は 0、'1' は 1)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

CLASSES = (0, 1)  # この単元で使う数字
IMAGE_SIZE = 28  # 元の画像の 1 辺の画素数
POOL = 4  # 4×4 画素ずつ平均する
SIZE = IMAGE_SIZE // POOL  # 縮小後の 1 辺の画素数(7)
NUM_PIXELS = SIZE * SIZE  # 入力の数(49)
THRESHOLD = 0.5  # これより大きい画素を 1 にする
KEYS = ("x_train", "y_train", "x_test", "y_test")


def load_mnist(path):
    """MNIST の npz を読み込む(前処理はしない)。

    引数:
        path (str | pathlib.Path): npz ファイルのパス。キーは x_train・y_train・x_test・y_test。
    戻り値:
        tuple: (x_train, y_train, x_test, y_test)。
            x_*: shape (N, 28, 28) の uint8(0〜255)、y_*: shape (N,) のラベル(0〜9)。
    例外:
        FileNotFoundError: ファイルがないとき。
        ValueError: キーが足りない、または形が違うとき。
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"MNIST file not found: {path} (put mnist.npz in the exercise directory, see README)"
        )
    with np.load(path) as data:
        missing = [key for key in KEYS if key not in data.files]
        if missing:
            raise ValueError(f"{path}: missing keys {missing}")
        x_train, y_train, x_test, y_test = (data[key] for key in KEYS)
    for name, x, y in (("train", x_train, y_train), ("test", x_test, y_test)):
        if x.ndim != 3 or x.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE) or y.shape != (len(x),):
            raise ValueError(
                f"{path}: x_{name} must have shape (N, 28, 28) and y_{name} shape (N,), "
                f"got {x.shape} and {y.shape}"
            )
    return x_train, y_train, x_test, y_test


def select_classes(images, labels, classes=CLASSES):
    """指定した数字の画像だけを、元の順番のまま取り出す。

    引数:
        images (np.ndarray): shape (N, ...) の画像。
        labels (np.ndarray): shape (N,) のラベル(0〜9)。
        classes (Sequence[int]): 取り出す数字。既定は (0, 1)。
    戻り値:
        tuple[np.ndarray, np.ndarray]: (取り出した画像, ラベル)。
            ラベルは classes の中の位置(0, 1, 2, ...)に付け替える。
            classes = (0, 1) なら、数字とラベルは同じ('0' → 0、'1' → 1)。
    例:
        labels = [3, 0, 1, 7, 1]、classes = (0, 1) → 画像 1・2・4 番目、ラベル [0, 1, 1]
        classes = (7, 3) → 画像 0・3 番目、ラベル [1, 0](7 → 0、3 → 1)
    """
    labels = np.asarray(labels)
    mask = np.isin(labels, classes)
    lookup = {int(c): i for i, c in enumerate(classes)}
    new_labels = np.array([lookup[int(label)] for label in labels[mask]], dtype=int)
    return np.asarray(images)[mask], new_labels


def preprocess(images):
    """28×28 の画像を、7×7 の二値画像を行優先に並べた (N, 49) の 0.0 / 1.0 にする。

    手順: 画素の値を 0〜1 にする(÷ 255)→ 4×4 画素ずつ平均して 7×7 → 0.5 より大きければ 1。

    引数:
        images (np.ndarray): shape (N, 28, 28) の画像(0〜255)。
    戻り値:
        np.ndarray: shape (N, 49) の float の配列。値は 0.0 か 1.0。
    """
    x = np.asarray(images, dtype=float) / 255.0
    n = len(x)
    x = x.reshape(n, SIZE, POOL, SIZE, POOL).mean(axis=(2, 4))
    return (x.reshape(n, NUM_PIXELS) > THRESHOLD).astype(float)


def load_dataset(path, classes=CLASSES):
    """npz を読み、指定した数字だけを取り出して前処理する(main からはこれを呼ぶ)。

    引数:
        path (str | pathlib.Path): MNIST の npz ファイルのパス。
        classes (Sequence[int]): 使う数字。既定は (0, 1)。
    戻り値:
        tuple: (x_train, y_train, x_test, y_test)。
            x_*: shape (N, 49) の 0.0 / 1.0、y_*: shape (N,) の int のラベル(classes の中の位置)。
            既定の (0, 1) では、学習用 12,665 件、テスト用 2,115 件。
    例外:
        FileNotFoundError、ValueError: load_mnist と同じ。
    """
    x_train, y_train, x_test, y_test = load_mnist(path)
    x_train, y_train = select_classes(x_train, y_train, classes)
    x_test, y_test = select_classes(x_test, y_test, classes)
    return preprocess(x_train), y_train, preprocess(x_test), y_test
