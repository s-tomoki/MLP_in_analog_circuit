"""配布の重みを初期値にし、回路で使う画素の重みだけを更新して [49, 2, 2] の MLP を再学習する。

ひな形: parse_args は完成品。ほかの関数は例なので、従わなくてよい(README を参照)。

隠れ層は ReLU、出力層は恒等関数、損失は softmax と交差エントロピー(課題 4 と同じ)。
--pixels で指定した画素の、入力層の重みだけを更新する(MaskedOptimizer)。
使わない画素の重みは、学習を始める前に 0 にし、学習の間も 0 のまま変えない。
再学習の前(エポック 0)のテスト用の正解率と、エポックごとの学習用の損失・
学習用とテスト用の正解率を表示する。
最後に、重みを配布の重みと同じ形の npz に書き出す(ex3 の --weights にそのまま渡せる)。
--plot を指定したときは、学習曲線の図を PNG に保存する(任意)。

例:
    python src/main.py --weights model_weights.npz --pixels 23,24,31 --out retrained_3in.npz
    python src/main.py --weights model_weights.npz --pixels 16,19,23,24,31,32 \
        --out retrained_6in.npz
    python src/main.py --pixels 23,24,31 --out random_3in.npz   # 乱数の初期値から学習する
"""

import argparse
import sys
import time
from pathlib import Path

from classifier import accuracy, one_hot, predict_classes
from masking import input_weight_mask, prune_input_weights
from mnist_data import NUM_PIXELS, load_dataset
from plot import plot_learning_curve
from predict import parse_pixels
from weights_io import load_weights, save_weights

try:
    from nn_core import MLP, GradientDescent, MaskedOptimizer
except ImportError as e:
    sys.exit(
        f"error: cannot import nn_core ({e}). Copy your nn_core from ex4 into src/nn_core/ "
        "and add MaskedOptimizer to it."
    )

HIDDEN = 2  # 隠れ層のニューロン数
NUM_CLASSES = 2  # クラス '0' と '1'
DEFAULT_SEED = 0  # --weights を省略したときの乱数の初期値のシード(課題 4 と同じ)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Retrain the from-scratch MLP [49, 2, 2] (nn_core) on MNIST '0' and '1', "
        "updating only the input weights of the given pixels (the pixels used by the circuit)."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("mnist.npz"),
        help="MNIST file (.npz) with x_train, y_train, x_test, y_test (default: mnist.npz).",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Initial weights (.npz) in the distributed format, e.g. model_weights.npz "
        "(default: random initial weights from --seed).",
    )
    parser.add_argument(
        "--pixels",
        default=None,
        help="Comma-separated pixel indices to retrain, e.g. '23,24,31' (0..48, row-major, "
        "the same as ex3). Input weights of the other pixels are set to 0 and kept at 0. "
        "Default: all 49 pixels (no mask).",
    )
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs (default: 5).")
    parser.add_argument(
        "--learning-rate", type=float, default=0.001, help="Learning rate (default: 0.001)."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed for the random initial weights, used only without --weights "
        f"(default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("retrained_weights.npz"),
        help="Output file of the retrained weights, in the same format as the distributed "
        "weights (default: retrained_weights.npz).",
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
    try:
        args.pixels = parse_pixels(args.pixels)  # None または昇順の画素の番号のリスト
    except ValueError as e:
        parser.error(str(e))
    return args


def build_mlp(seed):
    """[49, 2, 2] の MLP を作る(課題 4 と同じ)。

    引数:
        seed (int): 重みの初期化に使うシード。
    戻り値:
        nn_core.MLP: 隠れ層 ReLU、出力層 identity、損失 softmax_cross_entropy の MLP。
    """
    # MLP([NUM_PIXELS, HIDDEN, NUM_CLASSES], ...) を作って返す(課題 4 の build_mlp と同じ)
    raise NotImplementedError


def set_initial_weights(mlp, weights_path, mask):
    """再学習の初期値を mlp に設定する。使わない画素の入力層の重みは 0 にする。

    引数:
        mlp (nn_core.MLP): build_mlp で作った MLP。
        weights_path (pathlib.Path | None): 初期値の重みの npz。None なら mlp の乱数の初期値を使う。
        mask (np.ndarray): input_weight_mask の戻り値。shape (2, 49)。
    戻り値:
        None
    例外:
        OSError: weights_path が読めないとき。
        ValueError: 重みの形が [49, 2, 2] でないとき。
    """
    # 1. weights_path が None なら mlp.get_weights()(乱数の初期値)、
    #    そうでなければ load_weights(weights_path)(配布の重みなど)を初期値にする
    # 2. prune_input_weights で使わない画素の重みを 0 にして、mlp.set_weights で設定する
    raise NotImplementedError


def train_and_evaluate(mlp, data, epochs, optimizer):
    """再学習の前の正解率を表示し、1 エポックずつ学習して、エポックごとに記録して表示する。

    引数:
        mlp (nn_core.MLP): 初期値を設定した MLP。
        data (tuple): (x_train, y_train, x_test, y_test)。x_* は shape (N, 49)、y_* は shape (N,)。
        epochs (int): エポック数。
        optimizer (nn_core.Optimizer): パラメータの更新に使う最適化手法(MaskedOptimizer)。
    戻り値:
        dict[str, list[float]]: エポック 1〜epochs の記録。
            "loss": 学習用の損失(そのエポックの平均)、"train_acc"・"test_acc": 正解率(0〜1)。
    """
    # 1. 学習用のラベルを one-hot の目標にする
    # 2. 再学習の前の学習用・テスト用の正解率を、次の形で 1 行表示する
    #    (スモークテストがこの行を読む):
    #    Epoch   0/5  train_acc: 0.7635  test_acc: 0.7882  (before retraining)
    # 3. エポックごとに次を繰り返す(課題 4 の train_and_evaluate と同じ):
    #    - mlp.train(..., 1, optimizer) で 1 エポック学習する(戻り値は長さ 1 の損失のリスト)
    #    - mlp.predict の出力から、学習用・テスト用の正解率を求める(accuracy)
    #    - 記録に加え、次の形で 1 行表示する(flush=True にすると、すぐに表示される):
    #      Epoch   1/5  loss: 0.xxxxxx  train_acc: 0.xxxx  test_acc: 0.xxxx  (0.4s)
    # 4. 記録の辞書を返す
    raise NotImplementedError


def main(argv=None):
    """コマンドラインの引数で再学習し、重みを書き出す(--plot を指定したときは学習曲線の図も)。

    戻り値:
        int: 終了コード。成功なら 0、データ・重みが読めない・出力が書けないときは 2。
    """
    # 0. args = parse_args(argv) でコマンドライン引数を読む
    #    (args.pixels は、昇順の画素の番号のリスト。--pixels を省略したときは None)
    # 1. 次をまとめて行い、ValueError・OSError(ファイルがないなど)のときは、
    #    "error: <メッセージ>" を標準エラー出力に表示して 2 を返す(トレースバックを出さない):
    #    - load_dataset(args.data) でデータを読む
    #    - input_weight_mask(args.pixels) でマスクを作る
    #    - build_mlp(args.seed) で MLP を作り、
    #      set_initial_weights(mlp, args.weights, mask) で初期値を設定する
    # 2. 学習の設定(初期値・画素・学習率・エポック数・件数)を 1 行表示する
    # 3. MaskedOptimizer(GradientDescent(args.learning_rate), [mask, None]) を作り
    #    (隠れ層 → 出力層の重みはマスクしない)、train_and_evaluate で再学習する
    # 4. テスト用の正解率を、次の形で表示する(スモークテストがこの行を読む):
    #    Test accuracy: 0.xxxx (xxxx/2115)
    # 5. save_weights で重みを args.out に書き出す。
    #    args.plot が None でなければ(--plot を指定したとき)、
    #    plot_learning_curve で図を args.plot に保存する(図は任意。作らなくてもよい)
    #    (書けないときは OSError。1 と同じようにメッセージを表示して 2 を返す)
    # 6. 書き出したファイルのパスを表示して 0 を返す
    raise NotImplementedError


if __name__ == "__main__":
    sys.exit(main())
