ex4 で作成した nn_core と差し替えること。

このフォルダ(src/nn_core/)に、課題 4 で拡張した nn_core の中身
(__init__.py, activation.py, layer.py, loss.py, mlp.py, neuron.py, optimizer.py)をコピーしてください。
コピーしたら、段階 1 として optimizer.py に MaskedOptimizer を加え、__init__.py から import できるように
します(詳しくは ex5/README.md の「段階 1」と templates/nn_core_additions.py を参照)。

nn_core がないままテストを実行すると、pytest は「src/nn_core/__init__.py がありません」と表示して止まります。
