"""段階 2: 再学習のスクリプトのスモークテスト(コマンドラインの大まかな動作)。

テスト対象: src/main.py(subprocess で実行する)

配布の重みを初期値にし、3 入力(--pixels 23,24,31)で 1 エポックだけ再学習して、終了コード・
重みの npz の形式・使わない画素の重みがちょうど 0 であること・使う画素と出力層の重みが変わること・
再学習の前の正解率が配布の重みを枝刈りしたときと同じであること・テスト用の正解率が再学習の前より上がり
基準を超えることを確かめる。書き出した npz をこのテストの側で nn_core に読み戻し、
main が表示した正解率と同じになることも確かめる。
--weights を省略したとき・ファイルがないときの動作も確かめる。
5 エポックの結果や、6 入力の結果は確かめない。学習曲線の図(--plot)は任意なので確かめない。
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
PIXELS = [23, 24, 31]  # 3 入力の回路で使う画素
# 1 エポックの再学習の後の、テスト用の正解率の基準。根拠は README を参照。
# 正しい実装なら、この基準を十分に上回る(再学習の前は 0.79 前後)。
MIN_TEST_ACCURACY = 0.90
# 配布の重みの、画素 23・24・31 以外の入力層の重みを 0 にしたときのテスト用の正解率(1667 / 2115)
ACCURACY_BEFORE = 1667 / 2115
SHAPES = {
    "layer_0_weights": (49, 2),
    "layer_0_bias": (2,),
    "layer_1_weights": (2, 2),
    "layer_1_bias": (2,),
}
ACCURACY_LINE = re.compile(r"^Test accuracy:\s*([0-9.]+)", re.MULTILINE)
BEFORE_LINE = re.compile(r"^Epoch\s+0/\d+\b.*?test_acc:\s*([0-9.]+)", re.MULTILINE)


def run_main(*args):
    """src/main.py を課題のディレクトリで実行し、CompletedProcess を返す。"""
    return subprocess.run(
        [sys.executable, str(MAIN), *args],
        cwd=EX_DIR,
        capture_output=True,
        text=True,
        timeout=300,
    )


def unused_rows(weights):
    """layer_0_weights (49, 2) のうち、PIXELS 以外の画素の行。"""
    return np.delete(weights, PIXELS, axis=0)


@pytest.fixture(scope="module")
def result(mnist_path, distributed_weights, tmp_path_factory):
    """配布の重みから 3 入力で EPOCHS エポック再学習し、(実行結果, npz のパス) を返す。"""
    weights = tmp_path_factory.mktemp("smoke") / "retrained_3in.npz"
    proc = run_main(
        "--data",
        str(mnist_path),
        "--weights",
        str(distributed_weights),
        "--pixels",
        ",".join(map(str, PIXELS)),
        "--epochs",
        str(EPOCHS),
        "--out",
        str(weights),
    )
    return proc, weights


def printed_test_accuracy(stdout):
    """標準出力の最後の "Test accuracy: 0.xxxx" の値を返す。"""
    matches = ACCURACY_LINE.findall(stdout)
    assert matches, f"'Test accuracy: <value>' line not found in stdout:\n{stdout}"
    return float(matches[-1])


def printed_accuracy_before(stdout):
    """標準出力の "Epoch   0/N ... test_acc: 0.xxxx" の値(再学習の前)を返す。"""
    matches = BEFORE_LINE.findall(stdout)
    assert matches, f"'Epoch   0/N ... test_acc: <value>' line not found in stdout:\n{stdout}"
    return float(matches[0])


def test_exits_successfully(result):
    """1 エポックの再学習が、終了コード 0 で終わる。

    条件: --weights(配布の重み)・--pixels 23,24,31・--epochs 1 と、--data・--out を指定して実行する
        (学習率は既定値、--plot はなし)。
    期待:
        - 終了コードが 0。
        - 標準出力に、再学習の前の "Epoch   0/1 ... test_acc: <0〜1 の値>" の行と、
          "Test accuracy: <0〜1 の値>" の行がある。
    """
    proc, _ = result
    assert proc.returncode == 0, proc.stderr
    assert 0.0 <= printed_accuracy_before(proc.stdout) <= 1.0
    assert 0.0 <= printed_test_accuracy(proc.stdout) <= 1.0


def test_weights_file_has_four_keys_and_shapes(result):
    """重みの npz が、配布の重みと同じ 4 つのキー・形・型になっている。

    期待:
        - キーは layer_0_weights・layer_0_bias・layer_1_weights・layer_1_bias の 4 つだけ。
        - 形は SHAPES のとおり(layer_0_weights は (49, 2)。(2, 49) なら転置を忘れている)。
        - dtype は float32。値に nan・inf がない。
    """
    _, weights = result
    assert weights.is_file()
    with np.load(weights) as data:
        assert sorted(data.files) == sorted(SHAPES)
        for key, shape in SHAPES.items():
            assert data[key].shape == shape, key
            assert data[key].dtype == np.float32, key
            assert np.all(np.isfinite(data[key])), key


def test_unused_pixel_weights_are_exactly_zero(result):
    """使わない画素(23・24・31 以外)の入力層の重みが、ちょうど 0 になっている。

    期待:
        - layer_0_weights の、画素 23・24・31 以外の 46 行がすべてちょうど 0.0。
          (0 でなければ、初期値の枝刈り・更新のたびのマスク・マスクの画素の番号のどれかを見直す)
        - 画素 23・24・31 の行は 0 ではない(使う画素の重みは残っている)。
    """
    _, weights = result
    with np.load(weights) as data:
        w0 = data["layer_0_weights"]
    assert np.count_nonzero(unused_rows(w0)) == 0, (
        "nonzero weights of unused pixels: "
        f"{sorted({int(i) for i in np.nonzero(w0)[0]} - set(PIXELS))}"
    )
    assert np.all(np.any(w0[PIXELS] != 0.0, axis=1))


def test_weights_are_retrained(result, distributed_weights):
    """使う画素の重みと、出力層の重み・バイアスが、配布の重みから変わっている(再学習されている)。

    期待(配布の重みと比べて):
        - layer_0_weights の画素 23・24・31 の行が変わっている。
        - layer_1_weights と layer_1_bias が変わっている(出力層にはマスクを掛けない)。
    """
    _, weights = result
    with np.load(weights) as data, np.load(distributed_weights) as initial:
        assert not np.allclose(data["layer_0_weights"][PIXELS], initial["layer_0_weights"][PIXELS])
        assert not np.allclose(data["layer_1_weights"], initial["layer_1_weights"])
        assert not np.allclose(data["layer_1_bias"], initial["layer_1_bias"])


def test_accuracy_before_retraining_is_pruned_distributed_weights(result):
    """再学習の前の正解率は、配布の重みの使わない画素を 0 にしたときの正解率と同じ。

    期待: "Epoch   0/1" の行の test_acc が ACCURACY_BEFORE(2,115 枚中 1,667 枚)と一致する
        (表示は小数 4 桁なので、許容誤差 abs=1e-4)。
        0.98 前後なら使わない画素の重みを 0 にしていない、
        0.5 前後なら --weights を読み込んでいない。
    """
    proc, _ = result
    assert printed_accuracy_before(proc.stdout) == pytest.approx(ACCURACY_BEFORE, abs=1e-4)


def test_test_accuracy_improves_and_exceeds_threshold(result):
    """1 エポックの再学習で、テスト用の正解率が再学習の前より上がり、MIN_TEST_ACCURACY を超える。

    期待:
        - 表示した "Test accuracy" が、"Epoch   0/1" の行の test_acc(再学習の前)より大きい。
        - "Test accuracy" が MIN_TEST_ACCURACY 以上。
        下回るときは、MaskedOptimizer・マスクの画素の番号・初期値の読み込みを見直す。
    """
    proc, _ = result
    before = printed_accuracy_before(proc.stdout)
    after = printed_test_accuracy(proc.stdout)
    assert after > before, f"before={before:.4f}, after={after:.4f}"
    assert after >= MIN_TEST_ACCURACY, f"test accuracy={after:.4f}"


def test_reloaded_weights_give_same_accuracy(result, mnist_path):
    """書き出した npz を nn_core に読み戻すと、表示したのと同じテスト用の正解率になる。

    条件: npz の layer_i_weights を転置して (ニューロン数, 入力の数) にし、
        MLP([49, 2, 2], activation="relu", output_activation="identity") に set_weights する
        (使わない画素の重みは npz の中で 0 なので、49 画素のまま推論してよい)。
        テスト用のデータで predict し、出力の大きい方をクラスとして正解率を求める。
    期待: main が表示した "Test accuracy" と一致する(表示は小数 4 桁なので、許容誤差 abs=1e-4)。
    """
    proc, weights = result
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


def test_random_initial_weights_without_weights_option(mnist_path, tmp_path):
    """--weights を省略すると乱数の初期値から学習し、そのときも使わない画素の重みはちょうど 0。

    条件: --weights なしで、--pixels 23,24,31・--epochs 1 を指定して実行する(シードは既定値)。
    期待:
        - 終了コードが 0。
        - 書き出した npz の、画素 23・24・31 以外の入力層の重みがすべてちょうど 0.0。
    """
    out = tmp_path / "random_3in.npz"
    proc = run_main(
        "--data",
        str(mnist_path),
        "--pixels",
        ",".join(map(str, PIXELS)),
        "--epochs",
        "1",
        "--out",
        str(out),
    )
    assert proc.returncode == 0, proc.stderr
    with np.load(out) as data:
        assert np.count_nonzero(unused_rows(data["layer_0_weights"])) == 0


def test_missing_weights_file_exits_with_error(mnist_path, tmp_path):
    """--weights のファイルがないと、エラーで終了する。

    条件: 存在しないファイルを --weights に与える。
    期待:
        - 終了コードが 0 以外。
        - 標準エラー出力にメッセージがある。Python のトレースバック(Traceback)ではない。
        - 重みの npz を作らない。
    """
    out = tmp_path / "retrained.npz"
    proc = run_main(
        "--data",
        str(mnist_path),
        "--weights",
        str(tmp_path / "missing.npz"),
        "--pixels",
        "23,24,31",
        "--epochs",
        "1",
        "--out",
        str(out),
    )
    assert proc.returncode != 0
    assert proc.stderr.strip(), "an error message is expected on stderr"
    assert "Traceback" not in proc.stderr, proc.stderr
    assert not out.exists()
