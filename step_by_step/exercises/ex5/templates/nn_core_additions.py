"""段階 1: nn_core に加えるクラスのひな形(MaskedOptimizer)。

このファイルは import して使うものではありません。下のブロックを、見出しに書いた nn_core のファイル
(src/nn_core/ にコピーした、課題 4 の自分の nn_core)に写して、`raise NotImplementedError` の部分を
実装してください。名前・引数は tests/test_masked_optimizer.py がこのとおりに使うので、変えないこと。

実装したら、`pytest -m stage1 -v` で確かめます。
"""

import numpy as np
from nn_core import Optimizer  # optimizer.py の中では不要(同じファイルに Optimizer がある)

# =============================================================================
# optimizer.py に加える(GradientDescent の後ろ)
# =============================================================================
#
# ファイルの先頭に `import numpy as np` がなければ加える。


class MaskedOptimizer(Optimizer):
    """別の Optimizer を包み、マスクが 0 の重みを更新しないようにする最適化手法(Decorator)。

    更新のたびに、各ニューロンの grad_weights にマスクを掛けてから、
    包んだ Optimizer の step を呼ぶ。
    W ← W - η (∂L/∂W ⊙ M) になるので、マスクが 0 の重みは今の値のまま変わらない。
    バイアスにはマスクを掛けない(包んだ Optimizer のとおりに更新する)。

    例:
        mask = np.zeros((2, 49))
        mask[:, [23, 24, 31]] = 1.0  # 2 個の隠れニューロンとも、画素 23・24・31 の重みだけ更新
        optimizer = MaskedOptimizer(GradientDescent(0.001), [mask, None])
        mlp.train(x_train, targets, 5, optimizer)
    """

    def __init__(self, optimizer, masks):
        """
        引数:
            optimizer (Optimizer): 包む最適化手法(例 GradientDescent(0.001))。
                実際の更新はこれが行う。
            masks (list[np.ndarray | None]): 層ごとのマスクのリスト(入力に近い層から順、
                長さは MLP の層の数)。各要素は、その層の重み W(Layer.get_weights() の W)と同じ
                shape (ニューロン数, 入力の数) の 0 / 1 の配列か、None(その層はマスクしない)。
                W[j, i] はニューロン j の i 番目の入力の重みで、マスクが 0 の重みは更新しない。
        """
        # optimizer と masks を属性に保存する
        # (masks の各要素は、None でなければ float の配列にしておく)
        raise NotImplementedError

    def step(self, mlp):
        """勾配にマスクを掛けてから、包んだ Optimizer で全ニューロンを 1 回更新する。

        引数:
            mlp (MLP): compute_gradients で勾配を求めた MLP。
        戻り値:
            None
        例外:
            ValueError: masks の長さが層の数(len(mlp.layers))と違う、または
                マスクの shape がその層の重みと違うとき(メッセージは英語)。
                このときは重みを変えない。
        """
        # 1. masks の長さと、各マスクの shape が (layer.num_neurons, layer.num_inputs) か確かめる。
        #    違えば ValueError(重みを変える前に確かめる)
        # 2. マスクが None でない層について、j 番目のニューロンの grad_weights に mask[j] を掛ける
        #    (重みが 0 でも、入力が 1 なら勾配は 0 にならない。だから更新のたびに掛ける)
        #    grad_bias には掛けない
        # 3. 包んだ Optimizer の step(mlp) を呼ぶ(重みの更新は、包んだ Optimizer に任せる)
        raise NotImplementedError


# =============================================================================
# __init__.py に加える
# =============================================================================
#
# from .optimizer import ... に MaskedOptimizer を加え、__all__ にも "MaskedOptimizer" を加える。
# これで `from nn_core import MaskedOptimizer` のように使えるようになる。
