"""最適化手法(求めた勾配を使ってパラメータをどう動かすか)。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .mlp import MLP


class Optimizer(ABC):
    """最適化手法の基底クラス。

    MLP が「何を最小化するか(損失とその勾配)」を担当し、Optimizer が
    「勾配を使ってパラメータをどう動かすか」を担当する。
    新しい最適化手法は、このクラスを継承して step を実装すれば MLP を変えずに差し替えられる。
    """

    @abstractmethod
    def step(self, mlp: MLP) -> None:
        """全ニューロンの weights / bias を 1 回更新する。

        使う勾配は、各ニューロンの grad_weights / grad_bias(MLP.compute_gradients で求めたもの)。
        """


class GradientDescent(Optimizer):
    """勾配降下法。パラメータを、勾配と逆の向きに「学習率 × 勾配」だけ動かす。"""

    def __init__(self, learning_rate: float):
        """
        Args:
            learning_rate: 学習率(1 回の更新でどれだけ動かすか)。正の値。

        Raises:
            ValueError: learning_rate が正でないとき。
        """
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        self.learning_rate = learning_rate

    def step(self, mlp: MLP) -> None:
        """全ニューロンの重み・バイアスを、勾配と逆の向きに「学習率 × 勾配」だけ動かす。"""
        for neuron in mlp.neurons():
            neuron.weights = neuron.weights - self.learning_rate * neuron.grad_weights
            neuron.bias = neuron.bias - self.learning_rate * neuron.grad_bias


class MaskedOptimizer(Optimizer):
    """別の Optimizer を包み、マスクが 0 の重みを更新しないようにする最適化手法(Decorator)。

    更新のたびに、各ニューロンの grad_weights にマスクを掛けてから、
    包んだ Optimizer の step を呼ぶ。
    W ← W - η (∂L/∂W ⊙ M) になるので、マスクが 0 の重みは今の値のまま変わらない。
    重みが 0 でも、その入力が 1 なら勾配は 0 にならないので、1 回の更新ごとに掛ける必要がある。
    バイアスにはマスクを掛けない(包んだ Optimizer のとおりに更新する)。
    MLP も包む Optimizer も変えずに、「一部の重みを固定する」機能だけを足せる。

    Attributes:
        optimizer: 包んだ最適化手法。実際の更新はこれが行う。
        masks: 層ごとのマスクのリスト(要素は float の配列か None)。

    例:
        mask = np.zeros((2, 49))
        mask[:, [23, 24, 31]] = 1.0  # 2 個の隠れニューロンとも、画素 23・24・31 の重みだけ更新
        optimizer = MaskedOptimizer(GradientDescent(0.001), [mask, None])
        mlp.train(x_train, targets, 5, optimizer)
    """

    def __init__(self, optimizer: Optimizer, masks):
        """
        Args:
            optimizer: 包む最適化手法(例 GradientDescent(0.001))。
            masks: 層ごとのマスクのリスト(入力に近い層から順、長さは MLP の層の数)。
                各要素は、その層の重み W(Layer.get_weights() の W)と同じ
                shape (ニューロン数, 入力の数) の 0 / 1 の配列か、None(その層はマスクしない)。
                W[j, i] はニューロン j の i 番目の入力の重みで、マスクが 0 の重みは更新しない。
        """
        self.optimizer = optimizer
        self.masks = [None if m is None else np.array(m, dtype=float) for m in masks]

    def step(self, mlp: MLP) -> None:
        """勾配にマスクを掛けてから、包んだ Optimizer で全ニューロンを 1 回更新する。

        Raises:
            ValueError: masks の長さが層の数と違う、またはマスクの shape がその層の重みと違うとき。
                このときは勾配も重みも変えない。
        """
        if len(self.masks) != len(mlp.layers):
            raise ValueError(
                f"masks must have {len(mlp.layers)} entries (one per layer), got {len(self.masks)}"
            )
        for i, (layer, mask) in enumerate(zip(mlp.layers, self.masks)):
            expected = (layer.num_neurons, layer.num_inputs)
            if mask is not None and mask.shape != expected:
                raise ValueError(f"masks[{i}] must have shape {expected}, got {mask.shape}")

        for layer, mask in zip(mlp.layers, self.masks):
            if mask is None:
                continue
            for neuron, row in zip(layer.neurons, mask):
                neuron.grad_weights = neuron.grad_weights * row
        self.optimizer.step(mlp)
