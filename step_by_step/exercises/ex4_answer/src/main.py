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
    return MLP(
        [NUM_PIXELS, HIDDEN, NUM_CLASSES],
        seed=seed,
        activation="relu",
        output_activation="identity",
        loss="softmax_cross_entropy",
    )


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
    x_train, y_train, x_test, y_test = data
    targets = one_hot(y_train, NUM_CLASSES)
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
    """コマンドラインの引数で学習し、重みを書き出す(--plot を指定したときは学習曲線の図も)。

    戻り値:
        int: 終了コード。成功なら 0、データが読めない・出力が書けないときは 2。
    """
    args = parse_args(argv)
    try:
        data = load_dataset(args.data)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    x_train, y_train, x_test, y_test = data
    print(
        f"layers=[{NUM_PIXELS}, {HIDDEN}, {NUM_CLASSES}]  activation=relu (out: identity)  "
        f"loss=softmax_cross_entropy  seed={args.seed}  lr={args.learning_rate}  "
        f"epochs={args.epochs}  train={len(x_train)}  test={len(x_test)}"
    )

    mlp = build_mlp(args.seed)
    history = train_and_evaluate(mlp, data, args.epochs, GradientDescent(args.learning_rate))

    correct = int((predict_classes(mlp.predict(x_test)) == y_test).sum())
    print(f"Test accuracy: {correct / len(y_test):.4f} ({correct}/{len(y_test)})")

    try:
        save_weights(mlp.get_weights(), args.out)
        print(f"Saved weights: {args.out}")
        if args.plot is not None:
            title = (
                f"[{NUM_PIXELS}, {HIDDEN}, {NUM_CLASSES}] relu/identity, softmax cross-entropy  "
                f"seed={args.seed}  lr={args.learning_rate}  epochs={args.epochs}  "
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
