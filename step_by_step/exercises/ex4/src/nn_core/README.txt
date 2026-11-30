ex2 で作成した nn_core と差し替えること。

このフォルダ(src/nn_core/)に、課題 2 で作った nn_core の中身
(__init__.py, activation.py, layer.py, loss.py, mlp.py, neuron.py, optimizer.py)をコピーしてください。
コピーしたら、段階 1 として次の機能を加えます(詳しくは ex4/README.md の「段階 1」と
templates/nn_core_additions.py を参照)。

- activation.py: 恒等関数 identity / identity_derivative と、名前 "identity"
- loss.py: softmax / softmax_cross_entropy / softmax_cross_entropy_grad / get_loss
- mlp.py: MLP の引数 loss(既定は "squared_error")
- __init__.py: 加えた関数を import できるようにする

nn_core がないままテストを実行すると、pytest は「src/nn_core/__init__.py がありません」と表示して止まります。
