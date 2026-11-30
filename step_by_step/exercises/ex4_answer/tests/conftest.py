"""pytest の共通設定。

tests/ 以下のテストを実行する前に pytest が自動で読み込む。
- src/ を import パスに加え、テストから `import nn_core`・`import mnist_data` などが
  できるようにする。
- src/nn_core/ に nn_core が置かれていなければ、テストを始めずに止める。
- 段階ごとにテストを選んで実行できるよう、マーカー stage1・stage2 を登録する
  (例: `pytest -m stage1`)。
- MNIST のファイル(mnist.npz)の場所を返す fixture `mnist_path` を用意する。
"""

import sys
from pathlib import Path

import pytest

EX_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = EX_DIR / "src"
MNIST_PATH = EX_DIR / "mnist.npz"

sys.path.insert(0, str(SRC_DIR))

STAGES = {
    "stage1": "段階1: nn_core の拡張(恒等関数、softmax と交差エントロピー、損失の選択)",
    "stage2": "段階2: MNIST での学習(スモークテスト)",
}


def pytest_configure(config):
    for name, description in STAGES.items():
        config.addinivalue_line("markers", f"{name}: {description}")
    if not (SRC_DIR / "nn_core" / "__init__.py").is_file():
        raise pytest.UsageError(
            "src/nn_core/__init__.py がありません。ex2 で作った nn_core を src/nn_core/ に"
            "コピーしてください(README の「準備」を参照)。"
        )


@pytest.fixture(scope="session")
def mnist_path():
    """MNIST の npz のパス。ファイルがなければ、そのテストをスキップする。"""
    if not MNIST_PATH.is_file():
        pytest.skip(f"{MNIST_PATH} がないためスキップします(README の「準備」を参照)")
    return MNIST_PATH
