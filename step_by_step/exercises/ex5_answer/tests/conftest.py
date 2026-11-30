"""pytest の共通設定。

tests/ 以下のテストを実行する前に pytest が自動で読み込む。
- src/ を import パスに加え、テストから `import nn_core`・`import weights_io` などが
  できるようにする。
- 課題 4 から引き継ぐ部品(src/nn_core/、src/classifier.py、src/weights_io.py)が
  置かれていなければ、テストを始めずに止める。
- 段階ごとにテストを選んで実行できるよう、マーカー stage1・stage2 を登録する
  (例: `pytest -m stage1`)。
- MNIST のファイル(mnist.npz)の場所を返す fixture `mnist_path` と、
  配布の重みの場所を返す fixture `distributed_weights` を用意する。
"""

import sys
from pathlib import Path

import pytest

EX_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = EX_DIR / "src"
MNIST_PATH = EX_DIR / "mnist.npz"
DISTRIBUTED_WEIGHTS = Path(__file__).resolve().parent / "data" / "model_weights.npz"

sys.path.insert(0, str(SRC_DIR))

STAGES = {
    "stage1": "段階1: nn_core の拡張(MaskedOptimizer)",
    "stage2": "段階2: 配布の重みからの再学習(スモークテスト)",
}

# 課題 4 から引き継ぐ部品: (ないと困るファイル, 置き方の説明)
EX4_PARTS = [
    (SRC_DIR / "nn_core" / "__init__.py", "課題 4 の src/nn_core/ の中身を src/nn_core/ に"),
    (SRC_DIR / "classifier.py", "課題 4 の src/classifier.py を src/ に"),
    (SRC_DIR / "weights_io.py", "課題 4 の src/weights_io.py を src/ に"),
]


def pytest_configure(config):
    for name, description in STAGES.items():
        config.addinivalue_line("markers", f"{name}: {description}")
    for path, how in EX4_PARTS:
        if not path.is_file():
            raise pytest.UsageError(
                f"{path.relative_to(EX_DIR).as_posix()} がありません。{how}"
                "コピーしてください(README の「準備」を参照)。"
            )


@pytest.fixture(scope="session")
def mnist_path():
    """MNIST の npz のパス。ファイルがなければ、そのテストをスキップする。"""
    if not MNIST_PATH.is_file():
        pytest.skip(f"{MNIST_PATH} がないためスキップします(README の「準備」を参照)")
    return MNIST_PATH


@pytest.fixture(scope="session")
def distributed_weights():
    """配布の重み(tests/data/model_weights.npz)のパス。"""
    assert DISTRIBUTED_WEIGHTS.is_file(), f"{DISTRIBUTED_WEIGHTS} is missing"
    return DISTRIBUTED_WEIGHTS
