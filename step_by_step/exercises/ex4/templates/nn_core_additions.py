"""段階 1: nn_core に加える関数のひな形。

このファイルは import して使うものではありません。各ブロックを、見出しに書いた nn_core のファイル
(src/nn_core/ にコピーした、課題 2 の自分の nn_core)に写して、`raise NotImplementedError` の部分を
実装してください。名前・引数・戻り値は tests/test_nn_core_ext.py がこのとおりに使うので、
変えないこと。

実装したら、`pytest -m stage1 -v` で確かめます。
"""

import numpy as np

# =============================================================================
# activation.py に加える
# =============================================================================


def identity(u):
    """恒等関数 f(u) = u。出力層で使い、ネットワークの出力 o をそのまま損失に渡す。

    引数:
        u (float | np.ndarray): 活性化関数に入る前の値(スカラーでも配列でもよい)。
    戻り値:
        np.ndarray: u と同じ値・同じ shape の float の配列(スカラーなら 0 次元の配列でよい)。
    例:
        identity(np.array([-2.0, 0.0, 3.0])) → [-2.0, 0.0, 3.0]
    """
    # u を float の配列にして返す(引数の配列そのものではなく、コピーを返すとよい)
    raise NotImplementedError


def identity_derivative(u):
    """恒等関数の導関数。どの u でも 1。

    引数:
        u (float | np.ndarray): 活性化関数に入る前の値。
    戻り値:
        np.ndarray: u と同じ shape の、すべて 1.0 の配列。
    例:
        identity_derivative(np.array([-2.0, 0.0, 3.0])) → [1.0, 1.0, 1.0]
    """
    # u と同じ shape の 1 の配列を作る(NumPy に「同じ shape で 1 を詰めた配列」を作る関数がある)
    raise NotImplementedError


# _ACTIVATIONS(名前 → (関数, 導関数) の辞書)に、次の 1 行を加える:
#     "identity": (identity, identity_derivative),
# これで get_activation("identity")、Neuron(..., activation="identity")、
# MLP(..., output_activation="identity") が使えるようになる。


# =============================================================================
# loss.py に加える
# =============================================================================


def softmax(o):
    """softmax 関数 p_k = exp(o_k) / Σ_j exp(o_j)。

    出力 o を、各要素が 0〜1 で総和が 1 の p に直す。p_k はクラス k である確率と見なせる。

    引数:
        o (np.ndarray): ネットワークの出力。shape (n_out,)。
    戻り値:
        np.ndarray: shape (n_out,) の配列。各要素が 0〜1 で、総和が 1。
    例:
        softmax(np.array([0.0, np.log(3.0)])) → [0.25, 0.75]
        softmax(np.array([1000.0, 1000.0])) → [0.5, 0.5](オーバーフローしない)
    """
    # 1. o を float の配列にする
    # 2. exp がオーバーフローしないよう、o の最大値を全要素から引く(引いても p は変わらない)
    # 3. 2 の exp を計算し、その総和で割る
    raise NotImplementedError


def softmax_cross_entropy(pred, target):
    """softmax と交差エントロピーをまとめた損失 L = -Σ_k target_k log p_k(p = softmax(pred))。

    引数:
        pred (np.ndarray): ネットワークの出力 o(softmax をかける前の値)。shape (n_out,)。
        target (np.ndarray): 正解(one-hot)。shape (n_out,)。
    戻り値:
        float: 損失の値。
    例:
        softmax_cross_entropy(np.array([0.0, np.log(3.0)]), np.array([0.0, 1.0]))
            → -log 0.75 ≈ 0.2877
        softmax_cross_entropy(np.array([800.0, 0.0]), np.array([0.0, 1.0])) → 800.0(nan にならない)
    """
    # log p_k を直接計算する: log p_k = (o_k - max o) - log Σ_j exp(o_j - max o)
    # (softmax で p を求めてから log を取ると、p_k が 0 に丸められたとき 0 × log 0 = nan になる)
    # target との積の総和に - を付け、Python の float にして返す
    raise NotImplementedError


def softmax_cross_entropy_grad(pred, target):
    """softmax_cross_entropy を pred(= o)で偏微分した値 ∂L/∂o = p - target。

    引数:
        pred (np.ndarray): ネットワークの出力 o。shape (n_out,)。
        target (np.ndarray): 正解(one-hot)。shape (n_out,)。
    戻り値:
        np.ndarray: shape (n_out,) の配列。
    例:
        softmax_cross_entropy_grad(np.array([0.0, np.log(3.0)]), np.array([0.0, 1.0]))
            → [0.25, -0.25]
    """
    # softmax(pred) から target を引く
    raise NotImplementedError


# 損失の名前 → (損失関数, 勾配) の辞書を、loss.py の末尾(関数を定義した後)に置く:
#     _LOSSES = {
#         "squared_error": (squared_error, squared_error_grad),
#         "softmax_cross_entropy": (softmax_cross_entropy, softmax_cross_entropy_grad),
#     }


def get_loss(name):
    """名前から (損失関数, その勾配) の組を取り出す(activation.py の get_activation と同じ形)。

    引数:
        name (str): "squared_error" または "softmax_cross_entropy"。
    戻り値:
        tuple: (loss, grad)。loss(pred, target) が損失の値、grad(pred, target) が ∂L/∂pred。
    例外:
        ValueError: 未知の名前が指定されたとき(メッセージは英語)。
    例:
        get_loss("softmax_cross_entropy") → (softmax_cross_entropy, softmax_cross_entropy_grad)
    """
    # name が _LOSSES になければ ValueError、あれば _LOSSES[name] を返す
    raise NotImplementedError


# =============================================================================
# mlp.py を変える
# =============================================================================
#
# 1. 先頭の import を、損失を名前で選べるように変える:
#        from .loss import get_loss
#
# 2. MLP.__init__ の引数の最後に loss を加える(既定は課題 2 と同じ二乗誤差):
#        def __init__(self, layer_sizes, seed=None, activation="sigmoid",
#                     output_activation=None, loss="squared_error"):
#    本体では、層を作る前に次の 2 行を加える(未知の名前なら get_loss が ValueError を出す):
#        self.loss = loss
#        self.loss_fn, self.loss_grad = get_loss(loss)
#
# 3. compute_gradients の squared_error / squared_error_grad を、self.loss_fn / self.loss_grad に
#    置き換える。ほかは変えない(逆伝播・正則化・train_step・train はそのまま)。
#        loss = self.loss_fn(pred, y)
#        errors = self.loss_grad(pred, y)
#    出力層が "identity" なら f'(u) = 1 なので、出力層の δ はちょうど p - y になる。
#
# 引数の名前や順番を変えないこと。loss を指定しなければ課題 2 と同じに動く(後方互換)。


# =============================================================================
# __init__.py に加える
# =============================================================================
#
# from .activation import ... に identity, identity_derivative を、
# from .loss import ... に get_loss, softmax, softmax_cross_entropy, softmax_cross_entropy_grad を
# 加え、__all__ にも同じ名前を加える。
# これで `from nn_core import softmax` のように使えるようになる。
