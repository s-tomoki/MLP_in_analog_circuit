"""学習曲線の図(講師が用意した部品。変更しなくてよい)。

matplotlib の Agg バックエンドで描くので、画面のない環境(リモートの端末など)でも PNG を保存できる。
日本語のフォントがない環境でも崩れないよう、図の文字は英語にしている。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def plot_learning_curve(losses, train_accuracies, test_accuracies, path, title=None):
    """エポックごとの損失と正解率を、左右 2 枚のグラフにして PNG に保存する。

    引数:
        losses (Sequence[float]): エポックごとの学習用の損失(そのエポックの平均)。
        train_accuracies (Sequence[float]): エポックごとの学習用の正解率(0〜1)。
        test_accuracies (Sequence[float]): エポックごとのテスト用の正解率(0〜1)。
        path (str | pathlib.Path): 保存先の PNG のパス。
        title (str | None): 図の上に書く文字(英語。学習の設定など)。省略可。
    戻り値:
        pathlib.Path: 保存したファイルのパス。
    例外:
        ValueError: 3 つの記録の長さがそろっていない、または空のとき。
    """
    if not (len(losses) == len(train_accuracies) == len(test_accuracies)) or not losses:
        raise ValueError(
            "losses, train_accuracies and test_accuracies must be non-empty and of the same "
            f"length, got {len(losses)}, {len(train_accuracies)}, {len(test_accuracies)}"
        )
    epochs = np.arange(1, len(losses) + 1)
    fig = Figure(figsize=(10, 4.2))
    FigureCanvasAgg(fig)
    ax_loss, ax_acc = fig.subplots(1, 2)

    ax_loss.plot(epochs, losses, marker="o", markersize=3)
    ax_loss.set_title("Training loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss (mean over the epoch)")
    ax_loss.grid(True, alpha=0.3)

    ax_acc.plot(epochs, train_accuracies, marker="o", markersize=3, label="train")
    ax_acc.plot(epochs, test_accuracies, marker="s", markersize=3, label="test")
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend(loc="lower right")

    if title:
        fig.suptitle(title, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
    else:
        fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=100)
    return path
