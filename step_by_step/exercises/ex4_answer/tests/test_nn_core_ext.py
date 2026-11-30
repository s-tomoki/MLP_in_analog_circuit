"""段階 1: nn_core の拡張のテスト(恒等関数、softmax と交差エントロピー、損失の選択)。

テスト対象: nn_core.activation(identity・identity_derivative・get_activation)、
    nn_core.loss(softmax・softmax_cross_entropy・softmax_cross_entropy_grad・get_loss)、
    nn_core.MLP(引数 loss)

名前が見つからなくても、ほかのテストは実行できるよう、`import nn_core` してから
`nn_core.softmax` のように使っている(見つからなければ、そのテストだけが AttributeError で失敗する)。
"""

import math

import nn_core
import numpy as np
import pytest

EPS = 1e-6  # 数値微分でずらす幅
GRAD_REL = 1e-5  # 数値微分との比較の許容誤差(相対)
GRAD_ABS = 1e-8  # 数値微分との比較の許容誤差(絶対)

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
T_AND = np.array([[1, 0], [1, 0], [1, 0], [0, 1]], dtype=float)  # 列 0 = 偽、列 1 = 真
T_XOR = np.array([[1, 0], [0, 1], [0, 1], [1, 0]], dtype=float)
Y_XOR_ONE_OUTPUT = np.array([[0], [1], [1], [0]], dtype=float)

# 学習の設定: (シード, 学習率, エポック数)
AND_LINEAR = (0, 0.5, 200)  # MLP([2, 2])、出力層 identity、softmax_cross_entropy
XOR_RELU = (0, 0.1, 500)  # MLP([2, 3, 2])、隠れ層 ReLU、出力層 identity、softmax_cross_entropy

# 課題 2 の参照値: MLP([2, 2, 1], seed=2)(シグモイド、損失を指定しない)を、
# 学習率 0.5 で XOR を 5 エポック学習したときの損失の履歴
SQUARED_ERROR_HISTORY = [0.1427734660, 0.1402741329, 0.1384636301, 0.1371694892, 0.1362465310]

# XOR_RELU の設定で 5 エポック学習したときの損失の履歴(解答の実装で計算した参照値)
CROSS_ENTROPY_HISTORY = [1.0382265087, 0.8687941518, 0.8203725057, 0.7962342888, 0.7870747870]


def make_mlp(layer_sizes, seed=0, activation="relu"):
    """出力層 identity、損失 softmax_cross_entropy の MLP を作る。"""
    return nn_core.MLP(
        layer_sizes,
        seed=seed,
        activation=activation,
        output_activation="identity",
        loss="softmax_cross_entropy",
    )


def numerical_derivative(f, o, k):
    """f(o) を o の k 番目の要素で偏微分した値を、中心差分で求める。"""
    plus = np.array(o, dtype=float)
    minus = np.array(o, dtype=float)
    plus[k] += EPS
    minus[k] -= EPS
    return (f(plus) - f(minus)) / (2 * EPS)


# ---------------------------------------------------------------- 恒等関数


@pytest.mark.stage1
def test_identity_values():
    """恒等関数 f(u) = u の値。

    条件: 負・0・正の値を並べた配列と、スカラーを与える。
    期待: 同じ値・同じ shape の配列が返る(許容誤差 abs=1e-12)。スカラーでも同じ値。
    """
    # Arrange
    u = np.array([[-2.5, 0.0], [0.3, 1000.0]])

    # Act
    out = nn_core.identity(u)

    # Assert
    assert np.shape(out) == u.shape
    np.testing.assert_allclose(out, u, atol=1e-12)
    assert nn_core.identity(-1.5) == pytest.approx(-1.5, abs=1e-12)


@pytest.mark.stage1
def test_identity_derivative_is_one():
    """恒等関数の導関数は、どの u でも 1。

    条件: 負・0・正の値を並べた配列と、スカラーを与える。
    期待: すべて 1 の、同じ shape の配列が返る。スカラーでも 1。
    """
    # Arrange
    u = np.array([-3.0, 0.0, 2.0])

    # Act
    out = nn_core.identity_derivative(u)

    # Assert
    assert np.shape(out) == u.shape
    np.testing.assert_array_equal(out, [1.0, 1.0, 1.0])
    assert nn_core.identity_derivative(-7.0) == 1.0


@pytest.mark.stage1
def test_get_activation_identity():
    """名前 "identity" で、恒等関数と導関数の組が取り出せる。

    条件: get_activation("identity") を呼ぶ。
    期待: (identity, identity_derivative) の組が返る。既存の名前("relu")も今までどおり使える。
    """
    # Act
    pair = nn_core.get_activation("identity")

    # Assert
    assert pair == (nn_core.identity, nn_core.identity_derivative)
    assert nn_core.get_activation("relu") == (nn_core.relu, nn_core.relu_derivative)


@pytest.mark.stage1
def test_identity_neuron_backward_passes_error_through():
    """恒等関数のニューロンでは、δ = e × f'(u) = e になる。

    条件: 重み (0.5, -0.3)、バイアス 0.1、活性化関数 "identity" の Neuron に入力 (1.0, 2.0) を
        与えて forward し(u = 0)、error = 0.7 で backward する。
    期待(許容誤差 abs=1e-12):
        - 出力は u そのもの = 0.0
        - grad_bias = 0.7、grad_weights = 0.7 × (1.0, 2.0) = (0.7, 1.4)
        - 戻り値 = 0.7 × (0.5, -0.3) = (0.35, -0.21)
    """
    # Arrange
    neuron = nn_core.Neuron(2, rng=np.random.default_rng(0), activation="identity")
    neuron.set_weights([0.5, -0.3], 0.1)

    # Act
    output = neuron.forward(np.array([1.0, 2.0]))
    prev_errors = neuron.backward(0.7)

    # Assert
    assert output == pytest.approx(0.0, abs=1e-12)
    assert neuron.grad_bias == pytest.approx(0.7, abs=1e-12)
    assert neuron.grad_weights == pytest.approx([0.7, 1.4], abs=1e-12)
    assert prev_errors == pytest.approx([0.35, -0.21], abs=1e-12)


# ---------------------------------------------------------------- softmax


@pytest.mark.stage1
@pytest.mark.parametrize("o", [[0.0, 0.0], [1.0, 2.0, 3.0], [-4.0, 0.5, 2.0, -0.1], [10.0, -10.0]])
def test_softmax_sums_to_one_and_is_between_zero_and_one(o):
    """softmax の出力は、各要素が 0〜1 で総和が 1。

    条件: 要素数・符号の違ういくつかの o を与える。
    期待: 戻り値の shape が o と同じ。各要素が 0 以上 1 以下、総和が 1(許容誤差 abs=1e-12)。
    """
    # Act
    p = nn_core.softmax(np.array(o))

    # Assert
    assert np.shape(p) == (len(o),)
    assert np.all(p >= 0.0) and np.all(p <= 1.0)
    assert np.sum(p) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.stage1
def test_softmax_values():
    """手計算できる softmax の値。

    条件: o = (0, log 3) と o = (0, 0, 0, 0) を与える。
    期待(許容誤差 abs=1e-12):
        - (0, log 3) → exp は (1, 3) なので (0.25, 0.75)
        - 全要素が同じなら一様: (0.25, 0.25, 0.25, 0.25)
        - 大きい o の要素ほど p も大きい(順番が変わらない)
    """
    # Act
    p = nn_core.softmax(np.array([0.0, math.log(3.0)]))
    uniform = nn_core.softmax(np.zeros(4))
    ordered = nn_core.softmax(np.array([0.5, -1.0, 2.0]))

    # Assert
    assert p == pytest.approx([0.25, 0.75], abs=1e-12)
    assert uniform == pytest.approx([0.25] * 4, abs=1e-12)
    assert list(np.argsort(ordered)) == [1, 0, 2]


@pytest.mark.stage1
@pytest.mark.parametrize("c", [-50.0, 3.0, 700.0])
def test_softmax_is_invariant_to_adding_a_constant(c):
    """o の全要素に同じ定数を足しても、softmax の結果は変わらない。

    条件: o = (1.0, -2.0, 0.5) と、それに c を足した o + c を与える。
    期待: 2 つの結果が一致する(許容誤差 rel=1e-9, abs=1e-12)。
    """
    # Arrange
    o = np.array([1.0, -2.0, 0.5])

    # Act
    p = nn_core.softmax(o)
    p_shifted = nn_core.softmax(o + c)

    # Assert
    assert p_shifted == pytest.approx(p, rel=1e-9, abs=1e-12)


@pytest.mark.stage1
def test_softmax_does_not_overflow():
    """大きな値でもオーバーフローしない(最大値を引いてから exp を計算する)。

    条件: NumPy のオーバーフローを例外にする設定で、o = (1000, 999) と o = (1000, 1000) を与える。
    期待: 例外が起きず、(1000, 999) → (1/(1+e⁻¹), e⁻¹/(1+e⁻¹)) ≈ (0.731059, 0.268941)、
        (1000, 1000) → (0.5, 0.5)(許容誤差 abs=1e-6)。nan を含まない。
    """
    # Arrange
    expected = [1 / (1 + math.exp(-1)), math.exp(-1) / (1 + math.exp(-1))]

    # Act
    with np.errstate(over="raise"):
        p = nn_core.softmax(np.array([1000.0, 999.0]))
        half = nn_core.softmax(np.array([1000.0, 1000.0]))

    # Assert
    assert not np.any(np.isnan(p))
    assert p == pytest.approx(expected, abs=1e-6)
    assert half == pytest.approx([0.5, 0.5], abs=1e-6)


@pytest.mark.stage1
def test_softmax_does_not_modify_input():
    """softmax は、引数の配列を書き換えない。

    条件: o = (3.0, 1.0) のコピーを取ってから softmax(o) を呼ぶ。
    期待: 呼んだ後の o が、コピーと同じ値のまま。
    """
    # Arrange
    o = np.array([3.0, 1.0])
    original = o.copy()

    # Act
    nn_core.softmax(o)

    # Assert
    np.testing.assert_array_equal(o, original)


# ---------------------------------------------------------------- softmax と交差エントロピー


@pytest.mark.stage1
def test_softmax_cross_entropy_values():
    """softmax と交差エントロピーの損失 L = -Σ t_k log p_k の値。

    条件: o = (0, log 3)(p = (0.25, 0.75))に、正解 t = (0, 1) と t = (1, 0) を与える。
        o = (2, 2)(p = (0.5, 0.5))に、t = (1, 0) を与える。
    期待(許容誤差 abs=1e-12):
        - t = (0, 1) → -log 0.75 ≈ 0.287682
        - t = (1, 0) → -log 0.25 = log 4 ≈ 1.386294
        - o = (2, 2)、t = (1, 0) → log 2 ≈ 0.693147
        - 戻り値は実数(float)。
    """
    # Arrange
    o = np.array([0.0, math.log(3.0)])

    # Act
    loss_correct = nn_core.softmax_cross_entropy(o, np.array([0.0, 1.0]))
    loss_wrong = nn_core.softmax_cross_entropy(o, np.array([1.0, 0.0]))
    loss_half = nn_core.softmax_cross_entropy(np.array([2.0, 2.0]), np.array([1.0, 0.0]))

    # Assert
    assert isinstance(loss_correct, float)
    assert loss_correct == pytest.approx(-math.log(0.75), abs=1e-12)
    assert loss_wrong == pytest.approx(math.log(4.0), abs=1e-12)
    assert loss_half == pytest.approx(math.log(2.0), abs=1e-12)


@pytest.mark.stage1
def test_softmax_cross_entropy_with_large_outputs_is_finite():
    """出力の差が大きくても、損失が nan・inf にならない。

    条件: o = (800, 0) に、t = (1, 0)(よく当たっている)と t = (0, 1)(大きく外れている)を与える。
        p = softmax(o) の 2 番目の要素は 0 に丸められるので、p から log を取ると
        0 × log 0 = nan になる。
        log p_k = (o_k - max o) - log Σ_j exp(o_j - max o) で計算するとよい。
    期待: t = (1, 0) → 0、t = (0, 1) → 800(許容誤差 abs=1e-9)。どちらも有限の値。
    """
    # Arrange
    o = np.array([800.0, 0.0])

    # Act
    with np.errstate(over="raise"):
        loss_right = nn_core.softmax_cross_entropy(o, np.array([1.0, 0.0]))
        loss_wrong = nn_core.softmax_cross_entropy(o, np.array([0.0, 1.0]))

    # Assert
    assert math.isfinite(loss_right) and math.isfinite(loss_wrong)
    assert loss_right == pytest.approx(0.0, abs=1e-9)
    assert loss_wrong == pytest.approx(800.0, abs=1e-9)


@pytest.mark.stage1
def test_softmax_cross_entropy_grad_is_p_minus_t():
    """softmax と交差エントロピーの勾配 ∂L/∂o は p - t。

    条件: o = (0, log 3)(p = (0.25, 0.75))に t = (0, 1) を与える。o = (1.0, -0.5, 2.0) に
        t = (0, 0, 1) を与える。
    期待(許容誤差 abs=1e-12):
        - (0.25, 0.75) - (0, 1) = (0.25, -0.25)
        - 3 要素の場合は softmax(o) - t と一致し、shape は (3,)。
        - 勾配の総和は 0(p も t も総和が 1 なので)。
    """
    # Arrange
    o3 = np.array([1.0, -0.5, 2.0])
    t3 = np.array([0.0, 0.0, 1.0])

    # Act
    grad = nn_core.softmax_cross_entropy_grad(np.array([0.0, math.log(3.0)]), np.array([0.0, 1.0]))
    grad3 = nn_core.softmax_cross_entropy_grad(o3, t3)

    # Assert
    assert grad == pytest.approx([0.25, -0.25], abs=1e-12)
    assert np.shape(grad3) == (3,)
    assert grad3 == pytest.approx(nn_core.softmax(o3) - t3, abs=1e-12)
    assert np.sum(grad3) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.stage1
@pytest.mark.parametrize(
    "o, t",
    [
        ([0.3, -1.2], [0.0, 1.0]),
        ([2.0, 1.0, -0.5], [1.0, 0.0, 0.0]),
        ([-0.7, 0.4, 1.1, 0.0], [0.0, 0.0, 1.0, 0.0]),
    ],
)
def test_softmax_cross_entropy_grad_matches_numerical_gradient(o, t):
    """softmax_cross_entropy_grad が、softmax_cross_entropy の数値微分と一致する。

    条件: o の各要素を ±h(h = EPS)ずらしたときの softmax_cross_entropy の中心差分を求める。
    期待: softmax_cross_entropy_grad(o, t) と一致する(許容誤差 rel=GRAD_REL, abs=GRAD_ABS)。
    """
    # Arrange
    o = np.array(o)
    t = np.array(t)
    numerical = [
        numerical_derivative(lambda v: nn_core.softmax_cross_entropy(v, t), o, k)
        for k in range(len(o))
    ]

    # Act
    grad = nn_core.softmax_cross_entropy_grad(o, t)

    # Assert
    assert grad == pytest.approx(numerical, rel=GRAD_REL, abs=GRAD_ABS)


@pytest.mark.stage1
def test_get_loss():
    """名前から (損失関数, 勾配) の組が取り出せる。未知の名前は ValueError。

    条件: "squared_error"、"softmax_cross_entropy"、"hinge"(用意していない)を指定する。
    期待: 前の 2 つは対応する関数の組が返り、"hinge" は ValueError を送出する。
    """
    # Act
    squared = nn_core.get_loss("squared_error")
    cross_entropy = nn_core.get_loss("softmax_cross_entropy")

    # Assert
    assert squared == (nn_core.squared_error, nn_core.squared_error_grad)
    assert cross_entropy == (nn_core.softmax_cross_entropy, nn_core.softmax_cross_entropy_grad)
    with pytest.raises(ValueError):
        nn_core.get_loss("hinge")


# ---------------------------------------------------------------- MLP


@pytest.mark.stage1
def test_mlp_rejects_unknown_loss():
    """MLP の loss に未知の名前を指定すると ValueError を送出する。

    条件: MLP([2, 2], loss="hinge") を作る。
    期待: ValueError が送出される。
    """
    with pytest.raises(ValueError):
        nn_core.MLP([2, 2], seed=0, loss="hinge")


@pytest.mark.stage1
def test_mlp_default_loss_is_squared_error():
    """loss を指定しないときは、課題 2 と同じ二乗誤差のまま(後方互換)。

    条件: 重み (0.5, -0.3)、バイアス 0.1 の MLP([2, 1])(シグモイド、loss を指定しない)に、
        入力 (1.0, 2.0)、正解 1.0 を与えて compute_gradients を呼ぶ。
        u = 0 なので出力 0.5。
    期待(許容誤差 abs=1e-12):
        - 戻り値は 1/2 × (0.5 - 1)^2 = 0.125
        - grad_bias = (0.5 - 1) × σ'(0) = -0.125
    """
    # Arrange
    mlp = nn_core.MLP([2, 1], seed=0)
    mlp.set_weights([([[0.5, -0.3]], [0.1])])

    # Act
    loss = mlp.compute_gradients(np.array([1.0, 2.0]), np.array([1.0]))

    # Assert
    neuron = mlp.layers[0].neurons[0]
    assert loss == pytest.approx(0.125, abs=1e-12)
    assert neuron.grad_bias == pytest.approx(-0.125, abs=1e-12)


@pytest.mark.stage1
def test_mlp_default_loss_matches_ex2_reference_history():
    """loss を指定しないとき、課題 2 と同じ学習曲線になる(後方互換)。

    条件: MLP([2, 2, 1], seed=2)(シグモイド、loss を指定しない)で、XOR を学習率 0.5 で
        5 エポック学習する。
    期待: 損失の履歴が SQUARED_ERROR_HISTORY(課題 2 の参照値)と一致する
        (許容誤差 rel=1e-6, abs=1e-9)。
    """
    # Arrange
    mlp = nn_core.MLP([2, 2, 1], seed=2)

    # Act
    history = mlp.train(X, Y_XOR_ONE_OUTPUT, 5, nn_core.GradientDescent(0.5))

    # Assert
    assert history == pytest.approx(SQUARED_ERROR_HISTORY, rel=1e-6, abs=1e-9)


@pytest.mark.stage1
def test_mlp_cross_entropy_output_error_is_p_minus_t():
    """出力層 identity・損失 softmax_cross_entropy では、出力層の誤差 δ が p - t になる。

    条件: 重みを設定した MLP([2, 2])(出力層 identity、loss="softmax_cross_entropy")に、
        入力 (1.0, 0.0)、正解 t = (0, 1) を与えて compute_gradients を呼ぶ。
        重みは出力 o = (0, log 3)、つまり p = (0.25, 0.75) になるように選んである。
    期待(許容誤差 abs=1e-12):
        - 戻り値は -log 0.75
        - 出力層の各ニューロンの grad_bias(= δ)が p - t = (0.25, -0.25)
        - grad_weights は δ × 入力 = ((0.25, 0), (-0.25, 0))
    """
    # Arrange
    mlp = make_mlp([2, 2])
    mlp.set_weights([([[0.0, 0.0], [math.log(3.0), 0.0]], [0.0, 0.0])])

    # Act
    loss = mlp.compute_gradients(np.array([1.0, 0.0]), np.array([0.0, 1.0]))

    # Assert
    out0, out1 = mlp.layers[-1].neurons
    assert loss == pytest.approx(-math.log(0.75), abs=1e-12)
    assert [out0.grad_bias, out1.grad_bias] == pytest.approx([0.25, -0.25], abs=1e-12)
    assert out0.grad_weights == pytest.approx([0.25, 0.0], abs=1e-12)
    assert out1.grad_weights == pytest.approx([-0.25, 0.0], abs=1e-12)


@pytest.mark.stage1
@pytest.mark.parametrize(
    "x, t",
    [
        (np.array([0.0, 1.0]), np.array([0.0, 1.0])),
        (np.array([1.0, 1.0]), np.array([1.0, 0.0])),
        (np.array([0.3, -0.8]), np.array([0.0, 1.0])),
    ],
)
def test_mlp_cross_entropy_gradient_check(x, t):
    """softmax_cross_entropy の MLP で、逆伝播の勾配が数値微分と一致する。

    条件: MLP([2, 3, 2], seed=1)(隠れ層 ReLU、出力層 identity、loss="softmax_cross_entropy")で
        compute_gradients を呼ぶ。数値微分は、各ニューロンの重み・バイアスを ±EPS ずらして
        softmax_cross_entropy(mlp.forward(x), t) の中心差分を求める。
    期待: 全ニューロンの grad_weights / grad_bias が数値微分と一致する
        (許容誤差 rel=GRAD_REL, abs=GRAD_ABS)。seed=1 では、ReLU の u が 0 に極端に近くならない。
    """
    # Arrange
    mlp = make_mlp([2, 3, 2], seed=1)

    def objective():
        return nn_core.softmax_cross_entropy(mlp.forward(x), t)

    # Act
    mlp.compute_gradients(x, t)

    # Assert
    for neuron in mlp.neurons():
        for i in range(len(neuron.weights)):
            original = neuron.weights[i]
            neuron.weights[i] = original + EPS
            plus = objective()
            neuron.weights[i] = original - EPS
            minus = objective()
            neuron.weights[i] = original
            numerical = (plus - minus) / (2 * EPS)
            assert neuron.grad_weights[i] == pytest.approx(numerical, rel=GRAD_REL, abs=GRAD_ABS)
        original = neuron.bias
        neuron.bias = original + EPS
        plus = objective()
        neuron.bias = original - EPS
        minus = objective()
        neuron.bias = original
        numerical = (plus - minus) / (2 * EPS)
        assert neuron.grad_bias == pytest.approx(numerical, rel=GRAD_REL, abs=GRAD_ABS)


@pytest.mark.stage1
def test_mlp_cross_entropy_learns_linearly_separable_and():
    """出力層 identity・softmax_cross_entropy の MLP([2, 2]) が、AND を学習できる。

    条件: AND_LINEAR の設定で、AND(2 クラス、線形に分けられる)を学習する。
        正解は one-hot で、真なら (0, 1)、偽なら (1, 0)。
    期待:
        - 最後のエポックの損失 < 最初のエポックの損失の 1/10。
        - 出力の大きい方で判定すると、4 通りすべて正解。
    """
    # Arrange
    seed, learning_rate, epochs = AND_LINEAR
    mlp = make_mlp([2, 2], seed=seed)

    # Act
    history = mlp.train(X, T_AND, epochs, nn_core.GradientDescent(learning_rate))

    # Assert
    assert history[-1] < 0.1 * history[0]
    np.testing.assert_array_equal(np.argmax(mlp.predict(X), axis=1), np.argmax(T_AND, axis=1))


@pytest.mark.stage1
def test_mlp_cross_entropy_learns_xor_with_relu():
    """隠れ層 ReLU・出力層 identity・softmax_cross_entropy の MLP([2, 3, 2]) が、XOR を学習できる。

    条件: XOR_RELU の設定で、XOR を学習する(正解は one-hot)。
    期待:
        - 最後のエポックの損失 < 0.05。
        - 出力の大きい方で判定すると、4 通りすべて正解。
    """
    # Arrange
    seed, learning_rate, epochs = XOR_RELU
    mlp = make_mlp([2, 3, 2], seed=seed)

    # Act
    history = mlp.train(X, T_XOR, epochs, nn_core.GradientDescent(learning_rate))

    # Assert
    assert history[-1] < 0.05
    np.testing.assert_array_equal(np.argmax(mlp.predict(X), axis=1), np.argmax(T_XOR, axis=1))


@pytest.mark.stage1
def test_mlp_cross_entropy_matches_reference_history():
    """仕様どおりに実装していれば、softmax_cross_entropy の学習曲線が参照値と一致する。

    条件: XOR_RELU のシード・学習率で、MLP([2, 3, 2])(隠れ層 ReLU、出力層 identity、
        loss="softmax_cross_entropy")に XOR を 5 エポック学習させる。
    期待: 損失の履歴が CROSS_ENTROPY_HISTORY と一致する(許容誤差 rel=1e-6, abs=1e-9)。
        一致しない場合は、損失の定義(log の底は e、1/2 を掛けない)・勾配の向き(p - t)・
        初期化(課題 2 と同じか)のどれかが仕様と違う。
    """
    # Arrange
    seed, learning_rate, _ = XOR_RELU
    mlp = make_mlp([2, 3, 2], seed=seed)

    # Act
    history = mlp.train(X, T_XOR, 5, nn_core.GradientDescent(learning_rate))

    # Assert
    assert history == pytest.approx(CROSS_ENTROPY_HISTORY, rel=1e-6, abs=1e-9)
