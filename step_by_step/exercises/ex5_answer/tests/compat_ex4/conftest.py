"""課題 4 のテスト(後方互換の確認用)の設定。

tests/compat_ex4/ には ex4_answer/tests/ のテストを入れてある(スモークテストは ex4 の main.py を
実行するので除く)。MaskedOptimizer を加えた後も、課題 4 の nn_core の拡張・講師の部品・推論ツールが
同じに動くことを確かめる。

ex4_answer からの変更は、ファイルの場所が 1 段深くなったことによるパスの書き換え
(`parent` → `parents[1]`、`parent.parent` → `parents[2]`)と、test_answer.py の名前を
test_ex4_answer.py に変えたこと(tests/test_answer.py と名前が重なるため)だけ。

ここのマーカー stage1・stage2 は課題 4 の段階(nn_core の拡張・MNIST での学習)で、
tests/conftest.py の stage1・stage2(課題 5 の段階)とは意味が違う。
`pytest -m stage1` は両方を選ぶので、課題 5 の分だけを実行するときは
`pytest -m stage1 tests/test_masked_optimizer.py` のようにファイルを指定する。
"""
