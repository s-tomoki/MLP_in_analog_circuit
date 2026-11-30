ex4 で作成した classifier.py と weights_io.py と差し替えること。

このフォルダ(src/)に、課題 4 の次の 2 つのファイルをコピーしてください(中身は変えなくてよい)。

- classifier.py   one_hot・predict_classes(課題 4 で作成)と accuracy
- weights_io.py   save_weights・load_weights など(重みの書き出しと読み込み)

nn_core は src/nn_core/ にコピーします(src/nn_core/README.txt を参照)。
mnist_data.py・plot.py・predict.py は課題 4 と同じもの(用意した部品)なので、コピーしなくてよい。

ファイルがないままテストを実行すると、pytest は「src/classifier.py がありません」のように表示して止まります。
