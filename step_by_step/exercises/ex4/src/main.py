"""MNIST の '0' と '1' を識別する [49, 2, 2] の MLP を nn_core で学習する。

隠れ層は ReLU、出力層は恒等関数、損失は softmax と交差エントロピー。
エポックごとに学習用の損失と、学習用・テスト用の正解率を表示する。
最後に、重みを配布の重みと同じ形の npz に書き出す。
--plot を指定したときは、学習曲線の図を PNG に保存する(任意)。

例:
    python src/main.py
    python src/main.py --data mnist.npz --epochs 25 --learning-rate 0.01 --seed 0 \
        --out model_weights.npz --plot learning_curve.png
"""

import argparse
import sys
import time
from pathlib import Path

from classifier import accuracy, one_hot, predict_classes
from mnist_data import NUM_PIXELS, load_dataset
from plot import plot_learning_curve
from weights_io import save_weights

try:
    from nn_core import MLP, GradientDescent
except ImportError as e:
    sys.exit(f"error: cannot import nn_core ({e}). Copy your nn_core from ex2 into src/nn_core/.")

HIDDEN = 2  # 隠れ層のニューロン数
NUM_CLASSES = 2  # クラス '0' と '1'
DEFAULT_SEED = 0  # 学習率 0.01 で、5 エポックでテスト用の正解率が 90 % を超えることを確認済み


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train a from-scratch MLP [49, 2, 2] (nn_core) on MNIST '0' and '1' "
        "(7x7 binary images) with softmax and cross-entropy."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("mnist.npz"),
        help="MNIST file (.npz) with x_train, y_train, x_test, y_test (default: mnist.npz).",
    )
    parser.add_argument("--epochs", type=int, default=25, help="Number of epochs (default: 25).")
    parser.add_argument(
        "--learning-rate", type=float, default=0.01, help="Learning rate (default: 0.01)."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed for the initial weights (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("model_weights.npz"),
        help="Output file of the trained weights, in the same format as the distributed "
        "weights (default: model_weights.npz).",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
        help="Output PNG file of the learning curve (optional; default: no figure).",
    )
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be >= 1.")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive.")
    return args


def build_mlp(seed):
    """[49, 2, 2] の MLP を作る。

    引数:
        seed (int): 重みの初期化に使うシード。
    戻り値:
        nn_core.MLP: 隠れ層 ReLU、出力層 identity、損失 softmax_cross_entropy の MLP。
    """
    # MLP([NUM_PIXELS, HIDDEN, NUM_CLASSES], ...) を作って返す。
    # activation・output_activation・loss の名前は、段階 1 で nn_core に加えたものを使う
    raise NotImplementedError


def train_and_evaluate(mlp, data, epochs, optimizer):
    """1 エポックずつ学習し、エポックごとに損失と正解率を記録して表示する。

    引数:
        mlp (nn_core.MLP): 学習する MLP(build_mlp で作ったもの)。
        data (tuple): (x_train, y_train, x_test, y_test)。x_* は shape (N, 49)、y_* は shape (N,)。
        epochs (int): エポック数。
        optimizer (nn_core.Optimizer): パラメータの更新に使う最適化手法。
    戻り値:
        dict[str, list[float]]: エポックごとの記録。
            "loss": 学習用の損失(そのエポックの平均)、"train_acc"・"test_acc": 正解率(0〜1)。
    """
    # 1. 学習用のラベルを one-hot の目標にする
    # 2. エポックごとに次を繰り返す:
    #    - mlp.train(..., 1, optimizer) で 1 エポック学習する(戻り値は長さ 1 の損失のリスト)
    #    - mlp.predict の出力から、学習用・テスト用の正解率を求める(accuracy)
    #    - 記録に加え、次の形で 1 行表示する(flush=True にすると、すぐに表示される):
    #      Epoch   1/25  loss: 0.112439  train_acc: 0.9753  test_acc: 0.9806  (0.3s)
    # 3. 記録の辞書を返す
    raise NotImplementedError


def main(argv=None):
    """コマンドラインの引数で学習し、重みを書き出す(--plot を指定したときは学習曲線の図も)。

    戻り値:
        int: 終了コード。成功なら 0、データが読めない・出力が書けないときは 2。
    """
    # 0. args = parse_args(argv) でコマンドライン引数を読む(args.data・args.epochs など)
    # 1. load_dataset(args.data) でデータを読む。ValueError・OSError(ファイルがないなど)のときは、
    #    "error: <メッセージ>" を標準エラー出力に表示して 2 を返す(トレースバックを出さない)
    # 2. 学習の設定(層の大きさ・シード・学習率・エポック数・件数)を 1 行表示する
    # 3. build_mlp(args.seed) と GradientDescent(args.learning_rate) を作り、
    #    train_and_evaluate で学習する
    # 4. テスト用の正解率を、次の形で表示する(スモークテストがこの行を読む):
    #    Test accuracy: 0.9825 (2078/2115)
    # 5. save_weights で重みを args.out に書き出す。
    #    args.plot が None でなければ(--plot を指定したとき)、
    #    plot_learning_curve で図を args.plot に保存する(図は任意。作らなくてもよい)
    #    (書けないときは OSError。1 と同じようにメッセージを表示して 2 を返す)
    # 6. 書き出したファイルのパスを表示して 0 を返す
    raise NotImplementedError


if __name__ == "__main__":
    sys.exit(main())
