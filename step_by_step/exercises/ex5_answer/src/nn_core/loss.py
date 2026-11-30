"""損失関数(ネットワークの出力と正解のずれを測る関数)。"""

import numpy as np


def squared_error(pred, target) -> float:
    """1 サンプル分の二乗誤差 L = 1/2 Σ_k (pred_k - target_k)^2。

    Args:
        pred: ネットワークの出力。shape (n_out,)。
        target: 正解。shape (n_out,)。

    Returns:
        損失の値(実数)。
    """
    diff = np.asarray(pred, dtype=float) - np.asarray(target, dtype=float)
    return float(0.5 * np.sum(diff**2))


def squared_error_grad(pred, target) -> np.ndarray:
    """squared_error を pred で偏微分した値 ∂L/∂pred。

    Args:
        pred: ネットワークの出力。shape (n_out,)。
        target: 正解。shape (n_out,)。

    Returns:
        shape (n_out,) の NumPy 配列。
    """
    return np.asarray(pred, dtype=float) - np.asarray(target, dtype=float)


def softmax(o) -> np.ndarray:
    """softmax 関数 p_k = exp(o_k) / Σ_j exp(o_j)。

    出力 o を、各要素が 0〜1 で総和が 1 の p に直す。p_k はクラス k である確率と見なせる。
    exp がオーバーフローしないよう、o の最大値を引いてから exp を計算する
    (全要素から同じ定数を引いても p は変わらない)。

    Args:
        o: ネットワークの出力。shape (n_out,)。

    Returns:
        shape (n_out,) の NumPy 配列。
    """
    o = np.asarray(o, dtype=float)
    e = np.exp(o - np.max(o))
    return e / np.sum(e)


def softmax_cross_entropy(pred, target) -> float:
    """softmax と交差エントロピーをまとめた損失 L = -Σ_k target_k log p_k(p = softmax(pred))。

    log p_k は、log p_k = (o_k - max o) - log Σ_j exp(o_j - max o) で計算する。
    p を求めてから log を取ると、p_k が 0 に丸められたときに 0 × log 0 = nan になるため。

    Args:
        pred: ネットワークの出力 o(softmax をかける前の値)。shape (n_out,)。
        target: 正解(one-hot)。shape (n_out,)。

    Returns:
        損失の値(実数)。
    """
    o = np.asarray(pred, dtype=float)
    t = np.asarray(target, dtype=float)
    shifted = o - np.max(o)
    log_p = shifted - np.log(np.sum(np.exp(shifted)))
    return float(-np.sum(t * log_p))


def softmax_cross_entropy_grad(pred, target) -> np.ndarray:
    """softmax_cross_entropy を pred(= o)で偏微分した値 ∂L/∂o = p - target。

    Args:
        pred: ネットワークの出力 o。shape (n_out,)。
        target: 正解(one-hot)。shape (n_out,)。

    Returns:
        shape (n_out,) の NumPy 配列。
    """
    return softmax(pred) - np.asarray(target, dtype=float)


_LOSSES = {
    "squared_error": (squared_error, squared_error_grad),
    "softmax_cross_entropy": (softmax_cross_entropy, softmax_cross_entropy_grad),
}


def get_loss(name: str):
    """名前から (損失関数, その勾配) の組を取り出す。

    Args:
        name: "squared_error"、"softmax_cross_entropy" のいずれか。

    Returns:
        (loss, grad) のタプル。loss(pred, target) が損失の値、grad(pred, target) が ∂L/∂pred。

    Raises:
        ValueError: 未知の名前が指定されたとき。
    """
    if name not in _LOSSES:
        raise ValueError(f"Unknown loss: {name!r} (choose from {sorted(_LOSSES)})")
    return _LOSSES[name]
