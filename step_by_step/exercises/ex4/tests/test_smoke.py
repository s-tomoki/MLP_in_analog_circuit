"""段階 2: 学習スクリプトのスモークテスト(コマンドラインの大まかな動作)。

テスト対象: src/main.py(subprocess で実行する)

1 エポックだけ学習して、終了コード・出力ファイル(重みの npz と学習曲線の PNG)の形式・
テスト用の正解率が基準を超えることを確かめる。書き出した npz をこのテストの側で nn_core に読み戻し、
main が表示した正解率と同じになることも確かめる。
25 エポックの学習の結果や、最高の正解率は確かめない。
"""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from mnist_data import load_dataset
from nn_core import MLP

pytestmark = pytest.mark.stage2

EX_DIR = Path(__file__).resolve().parent.parent
MAIN = EX_DIR / "src" / "main.py"

EPOCHS = 1
# 1 エポックでのテスト用の正解率の基準。根拠は README を参照。
# 正しい実装なら 0.97 前後、壊れた実装(判定や one-hot の向きが逆など)なら 0.5 前後かそれ以下になる。
MIN_TEST_ACCURACY = 0.90
SHAPES = {
    "layer_0_weights": (49, 2),
    "layer_0_bias": (2,),
    "layer_1_weights": (2, 2),
    "layer_1_bias": (2,),
}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
ACCURACY_LINE = re.compile(r"^Test accuracy:\s*([0-9.]+)", re.MULTILINE)


def run_main(*args):
    """src/main.py を課題のディレクトリで実行し、CompletedProcess を返す。"""
    return subprocess.run(
        [sys.executable, str(MAIN), *args],
        cwd=EX_DIR,
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.fixture(scope="module")
def result(mnist_path, tmp_path_factory):
    """既定のシード・学習率で EPOCHS エポック学習し、(実行結果, npz のパス, PNG のパス) を返す。"""
    out_dir = tmp_path_factory.mktemp("smoke")
    weights = out_dir / "model_weights.npz"
    plot = out_dir / "learning_curve.png"
    proc = run_main(
        "--data",
        str(mnist_path),
        "--epochs",
        str(EPOCHS),
        "--out",
        str(weights),
        "--plot",
        str(plot),
    )
    return proc, weights, plot


def printed_test_accuracy(stdout):
    """標準出力の最後の "Test accuracy: 0.xxxx" の値を返す。"""
    matches = ACCURACY_LINE.findall(stdout)
    assert matches, f"'Test accuracy: <value>' line not found in stdout:\n{stdout}"
    return float(matches[-1])


def test_exits_successfully(result):
    """1 エポックの学習が、終了コード 0 で終わる。

    条件: --epochs 1 と、--data・--out・--plot を指定して実行する(シード・学習率は既定値)。
    期待: 終了コードが 0。標準出力に "Test accuracy: <0〜1 の値>" の行がある。
    """
    proc, _, _ = result
    assert proc.returncode == 0, proc.stderr
    assert 0.0 <= printed_test_accuracy(proc.stdout) <= 1.0


def test_weights_file_has_four_keys_and_shapes(result):
    """重みの npz が、配布の重みと同じ 4 つのキー・形・型になっている。

    期待:
        - キーは layer_0_weights・layer_0_bias・layer_1_weights・layer_1_bias の 4 つだけ。
        - 形は SHAPES のとおり(layer_0_weights は (49, 2)。(2, 49) なら転置を忘れている)。
        - dtype は float32。値に nan・inf がない。
    """
    _, weights, _ = result
    assert weights.is_file()
    with np.load(weights) as data:
        assert sorted(data.files) == sorted(SHAPES)
        for key, shape in SHAPES.items():
            assert data[key].shape == shape, key
            assert data[key].dtype == np.float32, key
            assert np.all(np.isfinite(data[key])), key


def test_learning_curve_png(result):
    """学習曲線の PNG ができている。

    期待: --plot のファイルがあり、PNG の形式(先頭が PNG のシグネチャ)で、中身が空でない。
    """
    _, _, plot = result
    assert plot.is_file()
    data = plot.read_bytes()
    assert data.startswith(PNG_SIGNATURE)
    assert len(data) > 1000


def test_test_accuracy_exceeds_threshold(result):
    """1 エポックの学習で、テスト用の正解率が MIN_TEST_ACCURACY を超える。

    期待: 表示した "Test accuracy" が MIN_TEST_ACCURACY 以上。
        下回るときは、softmax と交差エントロピー・one-hot・正解率の計算を見直す。
        実装が正しそうなら、既定のシードを変えてみる(README の「スモークテスト」を参照)。
    """
    proc, _, _ = result
    accuracy = printed_test_accuracy(proc.stdout)
    assert accuracy >= MIN_TEST_ACCURACY, f"test accuracy={accuracy:.4f}"


def test_reloaded_weights_give_same_accuracy(result, mnist_path):
    """書き出した npz を nn_core に読み戻すと、表示したのと同じテスト用の正解率になる。

    条件: npz の layer_i_weights を転置して (ニューロン数, 入力の数) にし、
        MLP([49, 2, 2], activation="relu", output_activation="identity") に set_weights する。
        テスト用のデータで predict し、出力の大きい方をクラスとして正解率を求める。
    期待: main が表示した "Test accuracy" と一致する(表示は小数 4 桁なので、許容誤差 abs=1e-4)。
        一致しないときは、npz に書く重みの向き(転置)や層の順番を見直す。
    """
    proc, weights, _ = result
    _, _, x_test, y_test = load_dataset(mnist_path)
    with np.load(weights) as data:
        params = [
            (data["layer_0_weights"].T, data["layer_0_bias"]),
            (data["layer_1_weights"].T, data["layer_1_bias"]),
        ]
    mlp = MLP([49, 2, 2], seed=0, activation="relu", output_activation="identity")
    mlp.set_weights(params)

    predicted = np.argmax(mlp.predict(x_test), axis=1)
    accuracy = float(np.mean(predicted == y_test))

    assert accuracy == pytest.approx(printed_test_accuracy(proc.stdout), abs=1e-4)


def test_missing_data_file_exits_with_error(tmp_path):
    """--data のファイルがないと、エラーで終了する。

    条件: 存在しないファイルを --data に与える。
    期待:
        - 終了コードが 0 以外。
        - 標準エラー出力にメッセージがある。Python のトレースバック(Traceback)ではない。
        - 重みの npz を作らない。
    """
    out = tmp_path / "model_weights.npz"
    proc = run_main(
        "--data",
        str(tmp_path / "missing.npz"),
        "--epochs",
        "1",
        "--out",
        str(out),
        "--plot",
        str(tmp_path / "curve.png"),
    )
    assert proc.returncode != 0
    assert proc.stderr.strip(), "an error message is expected on stderr"
    assert "Traceback" not in proc.stderr, proc.stderr
    assert not out.exists()
