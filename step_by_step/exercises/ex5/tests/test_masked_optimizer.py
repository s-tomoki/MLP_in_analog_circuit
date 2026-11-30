"""段階 1: MaskedOptimizer のテスト(マスクが 0 の重みを更新しない最適化手法)。

テスト対象: nn_core.MaskedOptimizer(nn_core/optimizer.py)

MaskedOptimizer(optimizer, masks) は、別の Optimizer を包む(Decorator)。step(mlp) のたびに、
各ニューロンの grad_weights にマスクを掛けてから、包んだ Optimizer の step を呼ぶ。
masks は層ごとのマスクのリストで、各要素は、その層の W(Layer.get_weights() の W)と同じ
shape (ニューロン数, 入力の数) の 0 / 1 の配列か、None(その層はマスクしない)。

名前が見つからなくても、ほかのテストは実行できるよう、`import nn_core` してから
`nn_core.MaskedOptimizer` のように使っている
(見つからなければ、そのテストだけが AttributeError で失敗する)。
"""

import nn_core
import numpy as np
import pytest

pytestmark = pytest.mark.stage1

LEARNING_RATE = 0.1

# [3, 2, 2] の MLP(隠れ層 ReLU、出力層 identity、softmax と交差エントロピー)の重み。
# 入力 0 を「使わない画素」とし、その重みは 0 にしてある(再学習の初期値と同じ状態)。
W0 = np.array([[0.0, 0.5, -0.3], [0.0, -0.4, 0.2]])
B0 = np.array([0.1, 0.3])  # 入力 (1, 1, 1) で u = (0.3, 0.1)。どちらの ReLU も動く
W1 = np.array([[0.3, -0.2], [-0.5, 0.4]])
B1 = np.array([0.0, 0.1])
MASK0 = np.array([[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])  # 入力 0 の重みだけを固定する
X = np.array([1.0, 1.0, 1.0])  # 使わない画素の入力も 1
T = np.array([0.0, 1.0])

# 小さな学習用のデータ(4 サンプル、どれも入力 0 が 1)
X_TRAIN = np.array([[1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]], dtype=float)
T_TRAIN = np.array([[1, 0], [0, 1], [0, 1], [1, 0]], dtype=float)


def make_mlp(w0=W0):
    """上の重みを設定した [3, 2, 2] の MLP を作る。"""
    mlp = nn_core.MLP(
        [3, 2, 2],
        seed=0,
        activation="relu",
        output_activation="identity",
        loss="softmax_cross_entropy",
    )
    mlp.set_weights([(w0, B0), (W1, B1)])
    return mlp


def make_mlp_with_gradients(w0=W0):
    """make_mlp の MLP で、入力 X・正解 T の勾配を求めておく(重みはまだ変えない)。"""
    mlp = make_mlp(w0)
    mlp.compute_gradients(X, T)
    return mlp


def gradients(mlp):
    """全層の (grad_weights の行列, grad_bias のベクトル) のリスト。"""
    return [
        (
            np.array([n.grad_weights for n in layer.neurons], dtype=float),
            np.array([n.grad_bias for n in layer.neurons], dtype=float),
        )
        for layer in mlp.layers
    ]


class RecordingOptimizer(nn_core.Optimizer):
    """テスト用の Optimizer。step を呼ばれた回数と、そのときの勾配を記録する。重みは変えない。"""

    def __init__(self):
        self.calls = 0
        self.seen = None

    def step(self, mlp):
        self.calls += 1
        self.seen = gradients(mlp)


# ---------------------------------------------------------------- マスクが 0 の重み


def test_masked_weights_stay_zero_even_with_nonzero_gradient():
    """マスクが 0 の重みは、勾配が 0 でなくても(入力が 1 でも)、更新の後も 0 のまま。

    条件: 入力 0 の重みが 0 の MLP に、入力 (1, 1, 1) で勾配を求める。
        MaskedOptimizer(GradientDescent(0.1), [MASK0, None]) で 1 回 step する。
    期待:
        - 前提として、入力 0 の重みの勾配は 0 でない
          (重みが 0 でも、入力が 1 なら勾配は 0 にならない)。
        - step の後も、入力 0 の重み(W[:, 0])はちょうど 0。
    """
    # Arrange
    mlp = make_mlp_with_gradients()
    optimizer = nn_core.MaskedOptimizer(nn_core.GradientDescent(LEARNING_RATE), [MASK0, None])
    grad_w0, _ = gradients(mlp)[0]
    assert np.all(grad_w0[:, 0] != 0.0), "precondition: the gradient of a zero weight is not zero"

    # Act
    optimizer.step(mlp)

    # Assert
    W, _ = mlp.layers[0].get_weights()
    np.testing.assert_array_equal(W[:, 0], [0.0, 0.0])


def test_masked_nonzero_weights_keep_their_values():
    """マスクが 0 の重みは「0 にする」のではなく「更新しない」。0 でない重みも元の値のまま。

    条件: 入力 0 の重みを (0.7, -0.6) にした MLP で勾配を求め、[MASK0, None] で 1 回 step する。
    期待: 入力 0 の重みは (0.7, -0.6) のまま(完全に一致)。
    """
    # Arrange
    w0 = W0.copy()
    w0[:, 0] = [0.7, -0.6]
    mlp = make_mlp_with_gradients(w0)
    optimizer = nn_core.MaskedOptimizer(nn_core.GradientDescent(LEARNING_RATE), [MASK0, None])

    # Act
    optimizer.step(mlp)

    # Assert
    W, _ = mlp.layers[0].get_weights()
    np.testing.assert_array_equal(W[:, 0], [0.7, -0.6])


def test_masked_weights_stay_zero_during_training():
    """マスクは 1 回の更新ごとに掛かる。何回更新しても、マスクが 0 の重みは 0 のまま。

    条件: 入力 0 の重みが 0 の MLP を、どのサンプルも入力 0 が 1 の 4 サンプルで、
        MLP.train(..., epochs=30, MaskedOptimizer(GradientDescent(0.1), [MASK0, None])) で学習する。
    期待:
        - 入力 0 の重みは、学習の後もちょうど 0。
        - マスクが 1 の重み(入力 1・2)は、初期値から変わっている(学習は進む)。
        - 損失が下がる(最後のエポックの損失 < 最初のエポックの損失)。
    """
    # Arrange
    mlp = make_mlp()
    optimizer = nn_core.MaskedOptimizer(nn_core.GradientDescent(LEARNING_RATE), [MASK0, None])

    # Act
    history = mlp.train(X_TRAIN, T_TRAIN, 30, optimizer)

    # Assert
    W, _ = mlp.layers[0].get_weights()
    np.testing.assert_array_equal(W[:, 0], [0.0, 0.0])
    assert not np.allclose(W[:, 1:], W0[:, 1:])
    assert history[-1] < history[0]


# ---------------------------------------------------------------- マスクが 1 の重みとバイアス


def test_unmasked_weights_are_updated_like_the_wrapped_optimizer():
    """マスクが 1 の重みは、包んだ Optimizer だけで更新したときと同じだけ更新される。

    条件: 同じ重み・同じ勾配の MLP を 2 つ作る。
        一方は GradientDescent(0.1) だけで、もう一方は
        MaskedOptimizer(GradientDescent(0.1), [MASK0, None]) で 1 回 step する。
    期待(許容誤差 abs=1e-12):
        - 1 層目のマスクが 1 の重み(入力 1・2)が、2 つで一致し、初期値から変わっている。
        - マスクしない 2 層目の重みとバイアスが、2 つで一致する。
    """
    # Arrange
    plain = make_mlp_with_gradients()
    masked = make_mlp_with_gradients()
    optimizer = nn_core.MaskedOptimizer(nn_core.GradientDescent(LEARNING_RATE), [MASK0, None])

    # Act
    nn_core.GradientDescent(LEARNING_RATE).step(plain)
    optimizer.step(masked)

    # Assert
    (W_plain, _), (W1_plain, b1_plain) = plain.get_weights()
    (W_masked, _), (W1_masked, b1_masked) = masked.get_weights()
    np.testing.assert_allclose(W_masked[:, 1:], W_plain[:, 1:], atol=1e-12)
    assert not np.allclose(W_masked[:, 1:], W0[:, 1:])
    np.testing.assert_allclose(W1_masked, W1_plain, atol=1e-12)
    np.testing.assert_allclose(b1_masked, b1_plain, atol=1e-12)


@pytest.mark.parametrize(
    "masks",
    [[np.ones((2, 3)), np.ones((2, 2))], [None, None], [np.ones((2, 3)), None]],
    ids=["all-ones", "all-none", "ones-and-none"],
)
def test_all_ones_mask_is_the_same_as_the_wrapped_optimizer(masks):
    """すべて 1 のマスク(または None)なら、包んだ Optimizer と完全に同じ結果になる。

    条件: 同じ重み・同じ勾配の MLP を 2 つ作り、GradientDescent(0.1) だけと、
        MaskedOptimizer(GradientDescent(0.1), masks) でそれぞれ 1 回 step する。
        masks はすべて 1 の配列、すべて None、1 と None の組み合わせの 3 通り。
    期待: 全層の重みとバイアスが完全に一致する。
    """
    # Arrange
    plain = make_mlp_with_gradients()
    masked = make_mlp_with_gradients()

    # Act
    nn_core.GradientDescent(LEARNING_RATE).step(plain)
    nn_core.MaskedOptimizer(nn_core.GradientDescent(LEARNING_RATE), masks).step(masked)

    # Assert
    for (W_p, b_p), (W_m, b_m) in zip(plain.get_weights(), masked.get_weights()):
        np.testing.assert_array_equal(W_m, W_p)
        np.testing.assert_array_equal(b_m, b_p)


def test_biases_are_updated():
    """バイアスにはマスクを掛けない。1 層目のマスクがすべて 0 でも、バイアスは更新される。

    条件: 同じ重み・同じ勾配の MLP を 2 つ作り、GradientDescent(0.1) だけと、
        1 層目のマスクがすべて 0 の MaskedOptimizer(GradientDescent(0.1), [zeros, None])
        でそれぞれ 1 回 step する。
    期待:
        - 1 層目の重みは初期値のまま(完全に一致)。
        - 1 層目のバイアスは初期値から変わり、GradientDescent だけのときと一致する(abs=1e-12)。
        - 2 層目のバイアスも、GradientDescent だけのときと一致する。
    """
    # Arrange
    plain = make_mlp_with_gradients()
    masked = make_mlp_with_gradients()
    optimizer = nn_core.MaskedOptimizer(
        nn_core.GradientDescent(LEARNING_RATE), [np.zeros((2, 3)), None]
    )

    # Act
    nn_core.GradientDescent(LEARNING_RATE).step(plain)
    optimizer.step(masked)

    # Assert
    (W_p, b_p), (_, b1_p) = plain.get_weights()
    (W_m, b_m), (_, b1_m) = masked.get_weights()
    np.testing.assert_array_equal(W_m, W0)
    assert not np.allclose(b_m, B0)
    np.testing.assert_allclose(b_m, b_p, atol=1e-12)
    np.testing.assert_allclose(b1_m, b1_p, atol=1e-12)


# ---------------------------------------------------------------- Decorator


def test_masked_optimizer_is_an_optimizer():
    """MaskedOptimizer は Optimizer を継承していて、MLP.train などにそのまま渡せる。

    条件: MaskedOptimizer(GradientDescent(0.1), [MASK0, None]) を作る。
    期待: nn_core.Optimizer のインスタンスである。
    """
    # Act
    optimizer = nn_core.MaskedOptimizer(nn_core.GradientDescent(LEARNING_RATE), [MASK0, None])

    # Assert
    assert isinstance(optimizer, nn_core.Optimizer)


def test_wraps_any_optimizer():
    """包む Optimizer は差し替えられる。マスクを掛けた勾配を、包んだ Optimizer に 1 回だけ渡す。

    条件: 勾配を記録するだけのテスト用の Optimizer(重みは変えない)を包み、1 回 step する。
    期待:
        - 包んだ Optimizer の step がちょうど 1 回呼ばれる。
        - そのときの 1 層目の grad_weights は、元の勾配 × MASK0(abs=1e-12)。
        - 1 層目の grad_bias と、2 層目の勾配は元のまま。
        - 重みとバイアスは変わらない(更新するのは包んだ Optimizer だけ)。
    """
    # Arrange
    mlp = make_mlp_with_gradients()
    (grad_w0, grad_b0), (grad_w1, grad_b1) = gradients(mlp)
    recorder = RecordingOptimizer()
    optimizer = nn_core.MaskedOptimizer(recorder, [MASK0, None])

    # Act
    optimizer.step(mlp)

    # Assert
    assert recorder.calls == 1
    (seen_w0, seen_b0), (seen_w1, seen_b1) = recorder.seen
    np.testing.assert_allclose(seen_w0, grad_w0 * MASK0, atol=1e-12)
    np.testing.assert_allclose(seen_b0, grad_b0, atol=1e-12)
    np.testing.assert_allclose(seen_w1, grad_w1, atol=1e-12)
    np.testing.assert_allclose(seen_b1, grad_b1, atol=1e-12)
    (W, b), (W1_after, b1_after) = mlp.get_weights()
    np.testing.assert_array_equal(W, W0)
    np.testing.assert_array_equal(b, B0)
    np.testing.assert_array_equal(W1_after, W1)
    np.testing.assert_array_equal(b1_after, B1)


def test_wrapped_optimizer_decides_the_update():
    """更新の大きさは包んだ Optimizer が決める(MaskedOptimizer は学習率を持たない)。

    条件: 同じ勾配の MLP を 2 つ作り、MaskedOptimizer(GradientDescent(0.1), [MASK0, None]) と
        MaskedOptimizer(GradientDescent(0.2), [MASK0, None]) でそれぞれ 1 回 step する。
    期待: マスクが 1 の重みの変化量は、学習率 0.2 の方がちょうど 2 倍(rel=1e-9)。
    """
    # Arrange
    small = make_mlp_with_gradients()
    large = make_mlp_with_gradients()

    # Act
    nn_core.MaskedOptimizer(nn_core.GradientDescent(0.1), [MASK0, None]).step(small)
    nn_core.MaskedOptimizer(nn_core.GradientDescent(0.2), [MASK0, None]).step(large)

    # Assert
    delta_small = small.layers[0].get_weights()[0][:, 1:] - W0[:, 1:]
    delta_large = large.layers[0].get_weights()[0][:, 1:] - W0[:, 1:]
    np.testing.assert_allclose(delta_large, 2.0 * delta_small, rtol=1e-9)


# ---------------------------------------------------------------- エラー


@pytest.mark.parametrize(
    "masks",
    [
        [np.ones((3, 2)), None],  # 1 層目の向きが逆((入力の数, ニューロン数))
        [np.ones((2, 4)), None],  # 入力の数が違う
        [None, np.ones((2, 3))],  # 2 層目の形が違う
        [np.ones((2, 3))],  # 層の数より少ない
        [np.ones((2, 3)), None, None],  # 層の数より多い
    ],
    ids=["transposed", "wrong-inputs", "wrong-layer-1", "too-few", "too-many"],
)
def test_mask_shape_mismatch_raises(masks):
    """マスクの形が重みと合わない、またはマスクの数が層の数と違うと ValueError。

    条件: [3, 2, 2] の MLP(1 層目の W は shape (2, 3)、2 層目は (2, 2))に、形の合わない masks の
        MaskedOptimizer(GradientDescent(0.1), masks) を作って step する
        (作るときと step のどちらでエラーにしてもよい)。
    期待: ValueError が送出される。重みとバイアスは変わらない。
    """
    # Arrange
    mlp = make_mlp_with_gradients()

    # Act / Assert
    with pytest.raises(ValueError):
        nn_core.MaskedOptimizer(nn_core.GradientDescent(LEARNING_RATE), masks).step(mlp)
    (W, b), (W1_after, b1_after) = mlp.get_weights()
    np.testing.assert_array_equal(W, W0)
    np.testing.assert_array_equal(b, B0)
    np.testing.assert_array_equal(W1_after, W1)
    np.testing.assert_array_equal(b1_after, B1)
