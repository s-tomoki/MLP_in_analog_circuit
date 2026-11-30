"""回帰テスト: 配布の重みでの出力が、参照実装の出力と 1 バイト単位で一致する。

テスト対象: src/main.py(subprocess で実行する)

期待値は tests/data/expected_*.csv(講師用の参照実装の出力)。学生には配布しない。
"""

import subprocess
import sys
from pathlib import Path

import pytest

EX_DIR = Path(__file__).resolve().parent.parent
MAIN = EX_DIR / "src" / "main.py"
WEIGHTS = EX_DIR / "model_weights.npz"
DATA = Path(__file__).resolve().parent / "data"

CASES = [
    ("3in", "23,24,31"),
    ("6in", "16,19,23,24,31,32"),
    ("all49", None),
]


@pytest.mark.parametrize(("name", "pixels"), CASES, ids=[c[0] for c in CASES])
def test_output_matches_reference(name, pixels, tmp_path):
    """配布の重みでの 3 通りの出力が expected_<name>.csv と同じバイト列。

    条件: --pixels 23,24,31 / 16,19,23,24,31,32 / 省略。
    期待: 終了コード 0 で、出力のファイルが expected_3in / 6in / all49.csv と完全に一致する。
    """
    # 準備 (Arrange)
    out = tmp_path / f"resistors_{name}.csv"
    args = [sys.executable, str(MAIN), "--weights", str(WEIGHTS), "--out", str(out)]
    if pixels is not None:
        args += ["--pixels", pixels]
    # 実行 (Act)
    proc = subprocess.run(args, cwd=EX_DIR, capture_output=True, text=True, timeout=60)
    # 検証 (Assert)
    assert proc.returncode == 0, proc.stderr
    assert out.read_bytes() == (DATA / f"expected_{name}.csv").read_bytes()
