"""配布の重みを初期値にし、回路で使う画素の重みだけを更新して [49, 2, 2] の MLP を再学習する。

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
    return MLP(
        [NUM_PIXELS, HIDDEN, NUM_CLASSES],
        seed=seed,
        activation="relu",
        output_activation="identity",
        loss="softmax_cross_entropy",
    )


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
    params = mlp.get_weights() if weights_path is None else load_weights(weights_path)
    mlp.set_weights(prune_input_weights(params, mask))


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
    x_train, y_train, x_test, y_test = data
    targets = one_hot(y_train, NUM_CLASSES)
    print(
        f"Epoch {0:3d}/{epochs}  train_acc: {accuracy(mlp.predict(x_train), y_train):.4f}  "
        f"test_acc: {accuracy(mlp.predict(x_test), y_test):.4f}  (before retraining)",
        flush=True,
    )
    history = {"loss": [], "train_acc": [], "test_acc": []}
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        (loss,) = mlp.train(x_train, targets, 1, optimizer)
        train_acc = accuracy(mlp.predict(x_train), y_train)
        test_acc = accuracy(mlp.predict(x_test), y_test)
        history["loss"].append(loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)
        print(
            f"Epoch {epoch:3d}/{epochs}  loss: {loss:.6f}  train_acc: {train_acc:.4f}  "
            f"test_acc: {test_acc:.4f}  ({time.perf_counter() - start:.1f}s)",
            flush=True,
        )
    return history


def main(argv=None):
    """コマンドラインの引数で再学習し、重みを書き出す(--plot を指定したときは学習曲線の図も)。

    戻り値:
        int: 終了コード。成功なら 0、データ・重みが読めない・出力が書けないときは 2。
    """
    args = parse_args(argv)
    try:
        data = load_dataset(args.data)
        mask = input_weight_mask(args.pixels, HIDDEN, NUM_PIXELS)
        mlp = build_mlp(args.seed)
        set_initial_weights(mlp, args.weights, mask)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    x_train, y_train, x_test, y_test = data
    init = f"random (seed={args.seed})" if args.weights is None else str(args.weights)
    pixels = "all 49" if args.pixels is None else ",".join(map(str, args.pixels))
    print(
        f"layers=[{NUM_PIXELS}, {HIDDEN}, {NUM_CLASSES}]  activation=relu (out: identity)  "
        f"loss=softmax_cross_entropy  init={init}  pixels={pixels}  lr={args.learning_rate}  "
        f"epochs={args.epochs}  train={len(x_train)}  test={len(x_test)}"
    )

    optimizer = MaskedOptimizer(GradientDescent(args.learning_rate), [mask, None])
    history = train_and_evaluate(mlp, data, args.epochs, optimizer)

    correct = int((predict_classes(mlp.predict(x_test)) == y_test).sum())
    print(f"Test accuracy: {correct / len(y_test):.4f} ({correct}/{len(y_test)})")

    try:
        save_weights(mlp.get_weights(), args.out)
        print(f"Saved weights: {args.out}")
        if args.plot is not None:
            title = (
                f"Retraining [{NUM_PIXELS}, {HIDDEN}, {NUM_CLASSES}]  init={init}  "
                f"pixels={pixels}  lr={args.learning_rate}  epochs={args.epochs}  "
                f"test accuracy={correct / len(y_test):.4f}"
            )
            plot_learning_curve(
                history["loss"], history["train_acc"], history["test_acc"], args.plot, title
            )
            print(f"Saved plot: {args.plot}")
    except OSError as e:
        print(f"error: cannot write output: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
