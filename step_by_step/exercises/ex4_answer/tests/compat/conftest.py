"""課題 2 のテスト(後方互換の確認用)の設定。

tests/compat/ には ex2_answer/tests/ のテストをそのまま入れてある。nn_core を拡張した後も、
損失を指定しなければ課題 2 と同じに動くことを確かめる。
ここのマーカー stage1〜stage4 は課題 2 の段階(tests/conftest.py の stage1・stage2 とは意味が違う)。
"""

STAGES = {
    "stage3": "課題 2 の段階3: ReLU 関数",
    "stage4": "課題 2 の段階4: ステップ関数(Straight-Through Estimator)",
}


def pytest_configure(config):
    for name, description in STAGES.items():
        config.addinivalue_line("markers", f"{name}: {description}")
