"""ラベルと目標の変換、判定、正解率。ex5 でも使う。

accuracy は完成品(predict_classes を実装すると使える)。one_hot と predict_classes を実装する。
"""

import numpy as np


def one_hot(labels, num_classes):
    """ラベルを one-hot の目標(正解のクラスだけ 1、ほかは 0)の行列にする。

    引数:
        labels (np.ndarray): shape (N,) の整数のラベル(0〜num_classes-1)。
        num_classes (int): クラスの数。
    戻り値:
        np.ndarray: shape (N, num_classes) の float の配列。i 行目は labels[i] 列だけ 1.0。
    例:
        one_hot([1, 0, 1], 2) → [[0, 1], [1, 0], [0, 1]]
    """
    # 0 の行列を作り、各行の labels[i] 列だけを 1 にする
    # (単位行列 np.eye(num_classes) の行を labels で選んでもよい)
    raise NotImplementedError


def predict_classes(outputs):
    """ネットワークの出力から、各サンプルのクラスを判定する(出力の大きい方)。

    softmax は大小の順を変えないので、softmax を計算しなくても判定は同じになる。

    引数:
        outputs (np.ndarray): shape (N, num_classes) の出力 o(MLP.predict の戻り値)。
    戻り値:
        np.ndarray: shape (N,) の整数の配列。出力が最大の列の番号。
    例:
        predict_classes([[0.2, 1.5], [3.0, -1.0]]) → [1, 0]
    """
    # 行ごとに、最大の要素の位置を求める(NumPy に「最大の位置」を返す関数がある。axis に注意)
    raise NotImplementedError


def accuracy(outputs, labels):
    """正解率(判定が正解と一致した割合)。

    引数:
        outputs (np.ndarray): shape (N, num_classes) の出力 o。
        labels (np.ndarray): shape (N,) の正解のラベル。
    戻り値:
        float: 0〜1 の正解率。
    例:
        accuracy([[0.2, 1.5], [3.0, -1.0]], [1, 1]) → 0.5
    """
    return float(np.mean(predict_classes(outputs) == np.asarray(labels)))
