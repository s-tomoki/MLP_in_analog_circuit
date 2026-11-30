# 課題 4: nn_core の拡張と MNIST の ‘0’ と ‘1’ の学習

## 1. 目的

- 課題 2 で作った `nn_core` に、恒等関数と **softmax と交差エントロピー** を加える。
- 拡張した `nn_core` で、7×7 の二値画像の ‘0’ と ‘1’ を識別する [49, 2, 2] の MLP を学習する。
- テスト用のデータで正解率を測り、学習した重みを **配布の重みと同じ形の npz** に書き出す。この npz は課題 3 の変換スクリプトで抵抗値の表にできます。

この課題はマイルストーン 2 の課題です。課題 3(重みから抵抗値への変換)と、ソフト担当の中で分担して並行に進めてください。
ここで作る部品(one-hot、判定)と、用意した部品(正解率、重みの書き出しと読み込み)は、課題 5(配布の重みからの再学習)でも使います。

## 2. 背景

### 2.1 データ: 7×7 の二値画像

MNIST は 28×28 の手書き数字の画像です。回路の入力を減らすため、次の手順で 49 画素の 0 / 1 にします。

1. 画素の値を 0〜1 にする(÷ 255)。
2. 4×4 画素ずつ平均して 7×7 にする。
3. 0.5 より大きければ 1、それ以外は 0 にする。

画素は行優先に並べます。画素 k は (行, 列) = (k // 7, k % 7) で、課題 3 の画素の番号と同じです。 この単元では ‘0’ と ‘1’ の 2
クラスだけを使います。件数は学習用 12,665 件、テスト用 2,115 件です。 この前処理をする部品は既に用意してあります(3.3)。

### 2.2 [49, 2, 2] の MLP と出力層

入力 49 → 隠れ層 2(ReLU)→ 出力 2 の MLP です。出力 $o_0$・$o_1$ は、それぞれクラス '0'・'1' らしさを表します。 出力層の活性化関数は
**恒等関数**(何もしない、$f(u) = u$)にします。回路の出力層も活性化関数なしで計算するので、同じ形になります。

学習では、出力を **softmax** で確率に直し、損失に **交差エントロピー** を使います。

$$ p_k = \frac{e^{o_k}}{\sum_j e^{o_j}}, \qquad L = -\sum_k t_k \log p_k $$

- $p_k$ は 0〜1 で、総和が 1 です。クラス k である確率と見なせます。2 クラスなら sigmoid 関数と同じ形で、$p_1 = \sigma(o_1 -
  o_0)$ です。
- $t$ は正解の **one-hot** ベクトルです(正解のクラスだけ 1、ほかは 0。'1' なら $t = (0, 1)$)。
- softmax と交差エントロピーをまとめて $o$ で微分すると、次のように簡単になります。

$$ \frac{\partial L}{\partial o_k} = p_k - t_k $$

出力層の活性化関数が恒等関数なら $f'(u) = 1$ なので、課題 2 の逆伝播のしくみ($\delta = e \cdot f'(u)$)に $e = p - t$
を渡すだけで、出力層の $\delta$ が $p - t$ になります。逆伝播・最急降下法の部分は、課題 2 のまま変えません。

**判定では softmax を計算しません。** softmax は大小の順を変えないので、出力 $o$ の大きい方を選ぶだけで同じ判定になります。

#### softmax の計算の注意

$o$ が大きいと $e^{o_k}$ がオーバーフローします(例: $e^{1000}$)。全要素から同じ定数を引いても $p$ は変わらないので、**最大値を引いてから
exp を計算します**。 また、$p_k$ を求めてから log を取ると、$p_k$ が 0 に丸められたときに $0 \times \log 0$ が `nan`
になります。損失では $\log p_k$ を次の式で直接計算するとよいでしょう。

$$ \log p_k = (o_k - \max_j o_j) - \log \sum_j e^{o_j - \max_j o_j} $$

### 2.3 重みの更新のしかた

`nn_core` の `MLP.train` は、課題 2 と同じく、学習用のサンプルを先頭から決まった順番で 1 件ずつ使って重みを更新します(**逐次更新**、または
**オンライン学習**)。 1 エポックは、学習用の 12,665 件を 1 回ずつ使うことです。乱数は重みの初期化にだけ使うので、同じシードなら毎回同じ結果になります。

## 3. 課題の内容と進め方

2 段階で進めます。

| 段階 | 内容 | テスト |
| --- | --- | --- |
| 段階 1 | 自分の `nn_core` に、恒等関数・ softmax と交差エントロピー・損失の選択を加える | ユニットテスト(配布)`pytest -m stage1` |
| 段階 2 | 拡張した `nn_core` で MNIST の '0' と '1' を学習するスクリプトを作る | スモークテスト(配布)`pytest -m stage2` |

### 3.1 準備

1. **`nn_core` の差し替え。** `src/nn_core/` には中身がありません(`README.txt` だけ)。課題 2 で作った自分の
   `nn_core`
   の中身(`__init__.py`・`activation.py`・`layer.py`・`loss.py`・`mlp.py`・`neuron.py`・`optimizer.py`)を、ここにコピーしてください。

   ```powershell
   # PowerShell の例(ex2 と ex4 が同じフォルダにある場合)。ex4/ で実行する
   Copy-Item ..\ex2\src\nn_core\*.py src\nn_core\
   ```

   コピーしないままテストを実行すると、pytest は「`src/nn_core/__init__.py` がありません」と表示して止まります。

2. **データセット。** MNIST のファイル `mnist.npz`(約 11 MB)を `ex4/`に置きます(課題のファイルと一緒に配布します)。 中身は
   28×28 の元の画像(0〜255 の uint8、10 クラス)で、前処理は既にコードに含まれています。 `mnist.npz` がないと、MNIST
   を使うテストはスキップ(SKIPPED)になります。

### 3.2 段階 1: nn_core の拡張

`templates/nn_core_additions.py` に、加える関数のひな形(名前・引数・戻り値の docstring
と処理の短いコメント)と、`mlp.py`・`__init__.py` の変え方を書いてあります。各ブロックを、見出しに書いた `src/nn_core/`
のファイルに写して実装してください。 名前・引数・戻り値は 4.1 のとおりにします(ユニットテストがこの名前で呼びます)。

1. `activation.py` に `identity`・`identity_derivative` を加え、名前 `"identity"` で選べるようにする。
2. `loss.py` に `softmax`・`softmax_cross_entropy`・`softmax_cross_entropy_grad`・`get_loss`
   を加える。
3. `mlp.py` の `MLP` に引数 `loss` を加え、`compute_gradients` で使う損失を選べるようにする。**既定は
   `"squared_error"`** のままにし、課題 2 と同じに動くようにする(後方互換)。
4. `__init__.py` で、加えた関数を `from nn_core import softmax` のように import できるようにする。

```bash
pytest -m stage1 -v
```

課題 2 のテスト(`ex2/tests/` の `test_*.py`)を `tests/ex2/` にコピーして `pytest tests/ex2`
を実行すると、拡張した後も課題 2 と同じに動くことを確かめられます(マーカー `stage3`・`stage4` の警告が出ることがありますが、無視してかまいません)。

### 3.3 段階 2: MNIST での学習

#### 用意した部品(完成品。中身は変えなくてよい)

| ファイル | 関数 | 内容 |
| --- | --- | --- |
| `src/mnist_data.py` | `load_dataset(path, classes=(0, 1))` | npz を読み、'0' と '1' だけを取り出して前処理する。`(x_train, y_train, x_test, y_test)` を返す。`x_*` は shape `(N, 49)` の 0.0 / 1.0、`y_*` は shape `(N,)` のラベル(クラス '0' は 0、'1' は 1) |
|  | `load_mnist`・`select_classes`・`preprocess` | `load_dataset` の中で使う部品(読み込み、クラスの抽出、2.1 の前処理) |
| `src/plot.py` | `plot_learning_curve(losses, train_accuracies, test_accuracies, path, title=None)` | エポックごとの損失と正解率の記録を受け取り、学習曲線の図を PNG に保存する。画面のない環境でも動く |
| `src/weights_io.py` | `save_weights(params, path)` | `MLP.get_weights()` の重みを、配布の重みと同じ形の npz(4.4)に書き出す |
|  | `load_weights(path)` | npz の重みを読み、`MLP.set_weights()` に渡せる形にする(課題 5 で配布の重みを読み込むときにも使う) |
|  | `weights_to_arrays`・`arrays_to_weights` | 上の 2 つの中で使う部品(nn_core の形 ⇔ npz の形。重みを転置する) |
| `src/classifier.py` | `accuracy(outputs, labels)` | 正解率。自分で作る `predict_classes` を使う |
| `src/predict.py` | (コマンドライン) | 推論ツール。与えた重みで、Pico 用のテストベクタごとの判定を表示する(5.2) |

`tests/test_mnist_data.py` は、データの部品のテストです(参照用。変更しなくてよい)。

#### 自分で作るもの(ひな形は例。従わなくてよい)

| ファイル | 内容 | 状態 |
| --- | --- | --- |
| `src/classifier.py` | one-hot への変換 `one_hot`、判定 `predict_classes`(`accuracy` は完成品) | ひな形 |
| `src/main.py` | コマンドライン引数の解析 `parse_args`(完成品)、MLP を作る `build_mlp`、学習と記録 `train_and_evaluate`、全体の流れ `main` | ひな形 |

なるべく多くのグループが完了できるよう **ひな形** を配布しますが、例として示すだけなので、**従わなくてかまいません**。
ファイルの分け方・関数の名前・引数は自由に変えてよいです。 **段階 2 の評価に使うのは、コマンドラインの動作と、出力(表示・ npz)だけ** です(4.2〜4.4)。

各関数の docstring に、引数と戻り値の型・形と例が書いてあります。`raise NotImplementedError` の部分を実装してください。
`classifier.py` → `main.py` の順に進めると、前の関数を使って後の関数を作れます。

### 3.4 進め方の例

1. 3.1 の準備をして、`pytest -v` を実行する。段階 1 のテストとスモークテストが失敗することを確かめる。
2. 段階 1 を実装し、`pytest -m stage1 -v` がすべて通ることを確かめる。
3. 段階 2 の `classifier.py`・`main.py` を実装する。自分で小さな例を作って確かめながら進めるとよい。
4. `pytest -v` がすべて通ることを確かめる。
5. 既定の設定(25 エポック)で学習し、正解率・書き出した重みを確かめる(`--plot` を付けると学習曲線の図も確かめられる)。
6. 書き出した重みを課題 3 のスクリプトで抵抗値の表にしてみる(5)。

## 4. 要件

### 4.1 段階 1 で加えるもの(名前・引数・戻り値は変えないこと)

#### `activation.py`

| 名前 | 内容 |
| --- | --- |
| `identity(u)` | 恒等関数。`u` と同じ値・同じ shape の float の配列を返す |
| `identity_derivative(u)` | 恒等関数の導関数。`u` と同じ shape の、すべて 1.0 の配列を返す |
| `get_activation("identity")` | `(identity, identity_derivative)` を返す(既存の名前で選ぶしくみに加える) |

#### `loss.py`

既存の `squared_error(pred, target)`・`squared_error_grad(pred, target)` と同じ形(引数は出力と正解の 2
つ、損失は `float`、勾配は配列)にします。

| 名前 | 内容 |
| --- | --- |
| `softmax(o)` | shape `(n,)` の `o` を、各要素が 0〜1 で総和が 1 の配列にする。最大値を引いてから exp を計算する(`o` = (1000, 999) でもオーバーフローしない)。`o` を書き換えない |
| `softmax_cross_entropy(pred, target)` | $L = -\sum_k t_k \log p_k$($p$ = `softmax(pred)`)を `float` で返す。`pred` は softmax をかける前の出力 $o$、`target` は one-hot。出力の差が大きくても(例 `pred` = (800, 0))`nan`・`inf` にならない |
| `softmax_cross_entropy_grad(pred, target)` | $\partial L / \partial o = p - t$。shape は `pred` と同じ |
| `get_loss(name)` | `"squared_error"`・`"softmax_cross_entropy"` から `(損失, 勾配)` の組を返す。未知の名前は `ValueError` |

#### `MLP(layer_sizes, seed=None, activation="sigmoid", output_activation=None, loss="squared_error")`

| 名前 | 内容 |
| --- | --- |
| 引数 `loss` | 損失の名前。既定は `"squared_error"`(課題 2 と同じ)。未知の名前なら `ValueError` |
| `compute_gradients` など | `loss` で選んだ損失とその勾配を使う。引数・戻り値は課題 2 と同じ(`l2_lambda`・`l1_lambda` もそのまま) |

出力層を `"identity"` にし、`loss="softmax_cross_entropy"` を選ぶと、逆伝播で出力層に入る誤差が $p - t$ になります。

```python
mlp = MLP([49, 2, 2], seed=0, activation="relu",
          output_activation="identity", loss="softmax_cross_entropy")
```

### 4.2 コマンドライン

`ex4/` ディレクトリで実行します。課題 2 の `main.py` と同じ書き方です。

```bash
python src/main.py
python src/main.py --data mnist.npz --epochs 25 --learning-rate 0.01 --seed 0 --out model_weights.npz --plot learning_curve.png
```

| 引数 | 説明 | デフォルト |
| --- | --- | --- |
| `--data` | MNIST の npz(キー `x_train`・`y_train`・`x_test`・`y_test`) | `mnist.npz` |
| `--epochs` | エポック数 | `25` |
| `--learning-rate` | 学習率 | `0.01` |
| `--seed` | 重みの初期化のシード | `0` |
| `--out` | 学習した重みを書き出す npz | `model_weights.npz` |
| `--plot` | 学習曲線の図(PNG)。**任意**: 指定したときだけ図を保存する | なし(図を作らない) |

ネットワークは [49, 2, 2](隠れ層 ReLU、出力層 identity、損失 softmax と交差エントロピー)に固定です。学習用のデータは全件(12,665
件)を使います。 `--data` のファイルがない・読めないときは、英語のメッセージを標準エラー出力に表示して、終了コード 0 以外で終わります(Python
のトレースバックを出さない)。 `parse_args` はひな形の中で完成品にしてあるので、`main.py` を自分で書く場合も、同じ引数の名前を使ってください。

### 4.3 表示

エポックごとに、学習用の損失(そのエポックの平均)と、学習用・テスト用の正解率を 1 行に表示します。 最後に、テスト用の正解率を
**`Test accuracy: <0〜1 の値>` で始まる 1 行** で表示します(スモークテストがこの行を読みます)。表示は英語にします。

```text
layers=[49, 2, 2]  activation=relu (out: identity)  loss=softmax_cross_entropy  seed=0  lr=0.01  epochs=25  train=12665  test=2115
Epoch   1/25  loss: 0.112439  train_acc: 0.9753  test_acc: 0.9806  (0.3s)
Epoch   2/25  loss: 0.066912  train_acc: 0.9771  test_acc: 0.9820  (0.7s)
...
Epoch  25/25  loss: 0.057686  train_acc: 0.9790  test_acc: 0.9825  (8.5s)
Test accuracy: 0.9825 (2078/2115)
Saved weights: model_weights.npz
Saved plot: learning_curve.png
```

正解率は、出力 $o$ の大きい方をそのクラスの判定とし、正解と一致した割合です。上の例の正解率・時間は、解答の実装で既定の設定のときのものです(時間は PC
によって変わります。1 エポック 1 秒前後が目安)。

### 4.4 出力するファイル

**重み(`--out`)** は、配布の重み(課題 3 の `model_weights.npz`)と **同じ 4 つのキー・同じ形・同じ型(float32)** の
npz にします。

| キー | 形 | 内容 |
| --- | --- | --- |
| `layer_0_weights` | (49, 2) | `W0[i, j]` は画素 i から隠れニューロン j への重み |
| `layer_0_bias` | (2,) | 隠れ層のバイアス |
| `layer_1_weights` | (2, 2) | `W1[j, k]` は隠れニューロン j から出力 k(クラス '0'・'1')への重み |
| `layer_1_bias` | (2,) | 出力層のバイアス |

**`nn_core` の `get_weights()` が返す W の形は (ニューロン数, 入力の数) で、npz とは逆向き** です。この転置は
`weights_io.py` の `save_weights`・`load_weights` が行うので、`get_weights()` の戻り値をそのまま
`save_weights` に渡せばよいです。

**学習曲線(`--plot`)** は **任意** です。作る場合は、`--plot` を指定したときだけ、`plot.py` の
`plot_learning_curve` を呼んで PNG に保存すればよいです。スモークテストは図を確かめません。

## 5. 重みを使うツール

### 5.1 課題 3 への渡し方

書き出した npz は、課題 3 の `--weights` にそのまま渡せます。

```bash
cd ../ex3
python src/main.py --weights ../ex4/model_weights.npz --pixels 23,24,31 --out resistors_3in_ex4.csv
```

ハードの回路に載せるのは、課題 5 で再学習した重みです。ここでは、自分で学習した重みでも変換できることを確かめましょう。

課題 5 では、配布の重みを `load_weights` で読み込んで学習を続けます。試しに、**課題 3 の `model_weights.npz`(配布の重み)を
`load_weights` で読み込んで [49, 2, 2](ReLU / identity)の MLP に `set_weights` し、テスト用の正解率が
0.9811(2,115 枚中 2,075 枚)になるか** 確かめておきましょう。

### 5.2 推論ツール predict.py

与えた重みで、Pico 用のテストベクタ(CSV)の 1 行ごとに、出力層の値と判定を表示します。配布の重み・自分で学習した重み(課題 4)・再学習した重み(課題
5)のどれでも使えます。 nn_core の恒等関数を使うので、**段階 1 を終えてから** 使ってください(`main.py` は使いません)。 配布の重みは、課題 3 の
`model_weights.npz` と同じものが `tests/data/model_weights.npz` にもあります。

```bash
python src/predict.py --weights model_weights.npz --pixels 23,24,31 --testvecs tests/data/cp1_3in_8patterns.csv
python src/predict.py --weights model_weights.npz --pixels 16,19,23,24,31,32 --testvecs tests/data/cp2_7x7_0.csv --out pred_6in_0.csv
```

| 引数 | 説明 | デフォルト |
| --- | --- | --- |
| `--weights` | 重みの npz(配布の重みと同じ 4 つのキー)。[49, 2, 2](隠れ層 ReLU、出力層 identity)の MLP に読み込む | (必須) |
| `--pixels` | 回路で使う画素の番号(コンマ区切り、課題 3 と同じ書き方)。指定すると、**それ以外の画素の入力層の重みを 0 にしてから** 推論する(回路はその画素しか見ないので、回路と同じ条件になる) | なし(重みをそのまま使う) |
| `--testvecs` | Pico 用のテストベクタの CSV(ヘッダなし、1 行 49 列の 0 / 1、行優先) | (必須) |
| `--out` | 表を CSV(ASCII)にも書き出す | なし |

テストベクタ 1 行ごとに、次の列の表を表示します(`--out` のときは同じ列の CSV)。最後に、件数と、判定が '0'・'1' の件数を表示します。

| 列 | 内容 |
| --- | --- |
| `id` | テストベクタの番号(1 から)。空行は数えない。**Pico(primary)の REPL に出る `[n/N]` の n と同じ** |
| `bits` | `--pixels` の画素の値を、番号の小さい順に並べた 0 / 1 の文字列(例 `101`)。`--pixels` がなければ空欄 |
| `o0`・`o1` | 出力層の値(softmax の前) |
| `y` | (o1 − o0) × 0.25。回路の出力 y に当たる(重みの単位) |
| `y_volt_ideal` | 3.3 × y。入力の 1 を 3.3 V としたときの理想的な電圧(参考値) |
| `pred` | 判定。o1 > o0 なら 1、そうでなければ 0 |

テストベクタの CSV は、Pico に置くものと同じです(`tests/data/` に
`cp1_3in_8patterns.csv`・`cp2-1_3in_7patterns.csv`・`cp2_7x7_0.csv`・`cp2_7x7_1.csv` を同梱)。
49 列でない行や 0 / 1 以外の値があると、行番号つきのメッセージを表示してエラーで終わります。

使い方:

- **CP2 で「ソフトの判定」を出す。** Pico に置いた CSV を `--testvecs` に、回路で使う画素を `--pixels` に指定します(3 入力は
  `23,24,31`、6 入力は `16,19,23,24,31,32`)。 回路に入れたベクタの番号(Pico の `[n/N]` の n)と `id`
  が対応するので、回路の判定(LED)と `pred` を `id` ごとに比べます。
- **重みによって判定がどう変わるかを調べる。** 同じテストベクタで、配布の重み・自分で学習した重み・再学習した重みを比べてみましょう(例: 3 入力の 8
  パターンのうち、再学習でどれの判定が変わるか)。
- **`y_volt_ideal` は参考値です。** オペアンプの出力の頭打ちや、抵抗を手持ちの値に丸めた影響は考えていません。実機で測った電圧は、LTspice
  のシミュレーションの値と比べてください。

## 6. テストについて

| ファイル | 内容 | マーカー |
| --- | --- | --- |
| `tests/test_nn_core_ext.py` | 段階 1 のユニットテスト(恒等関数、softmax、交差エントロピー、勾配の数値微分との比較、MLP の損失の選択と学習、後方互換) | `stage1` |
| `tests/test_smoke.py` | 段階 2 のスモークテスト(`main.py` を実行して大まかな動作を確かめる) | `stage2` |
| `tests/test_mnist_data.py` | 用意された部品(データの読み込みと前処理)のテスト。参照用で、変更しなくてよい | なし |
| `tests/test_predict.py` | 推論ツール `predict.py` のテスト。参照用で、変更しなくてよい。段階 1 を終えると通る(`tests/data/` の CSV がなければ一部をスキップ) | なし |

どのテストも完成品です。変更しないでください。

### 6.1 段階 1 のユニットテスト

課題 2 と同じく、各テストの docstring に「条件」と「期待」が書いてあります。失敗したら、まず docstring を読んで、何を確かめているかを確認してください。
課題 2 の参照値の学習曲線(損失を指定しない MLP)と一致するかも確かめます(後方互換)。

### 6.2 段階 2 のスモークテスト

`tests/test_smoke.py` は、`main.py` を **1 エポックだけ**(`--epochs 1`、ほかは既定値)実行して、次を確かめます。

- 終了コード 0 で終わり、`Test accuracy: ...` の行を表示する。
- 重みの npz が、4.4 の 4 つのキー・形・ float32 になっている。
- テスト用の正解率が **0.90 以上**。
- 書き出した npz をテストの側で `nn_core` に読み戻すと、表示した正解率と同じになる(重みの向きの確認)。
- `--data` のファイルがないと、トレースバックを出さずにエラーで終わる。

正しく実装すると、1 エポックでテスト用の正解率は 0.97〜0.98 程度になります。判定や one-hot の向きを間違えると、0.5 前後かそれ以下になります。
実装が正しそうなのに 0.90 を下回るときは、隠れ層の 2 個の ReLU がどちらも 0 しか出さない(dying ReLU)初期値になっているかもしれません。
`--seed` を変えて試し、正解率が上がるシードを `parse_args`
の既定値(`DEFAULT_SEED`)にしてください(スモークテストは既定のシードで実行します)。

> **注意: スモークテストは、大まかな動作だけを確かめます。** 25 エポックの学習の結果や、`classifier.py` の関数を 1
> つずつは確かめません。自分で小さな例を作って確かめてください。

1 エポックの学習に 1 秒前後かかるので、スモークテスト全体は数秒〜十数秒かかります。

### 6.3 テストが誤りを見つけるか

書いた実装をわざと間違えて、テストが失敗するかを見ると、テストが何を確かめているかが分かります(確かめたら元に戻すこと)。例えば:

- softmax で最大値を引かない
- 交差エントロピーの勾配を $t - p$ にする、log を忘れる
- 恒等関数の導関数を 0 にする
- one-hot のクラスの順を逆にする、判定で argmin を使う

## 7. 実行方法

### 準備

```bash
python -m pip install numpy matplotlib pytest
```

3.1 のとおり、`src/nn_core/` に自分の `nn_core` をコピーし、`mnist.npz` を `ex4/` に置きます。

### テスト

`ex4/` ディレクトリで実行します。

```bash
cd ex4
pytest -v                          # すべて
pytest -m stage1 -v                # 段階 1 のユニットテストだけ
pytest -m stage2 -v                # 段階 2 のスモークテストだけ
pytest -v tests/test_mnist_data.py # 既に用意された部品のテスト
pytest -v tests/test_predict.py    # 推論ツールのテスト
```

### 学習

4.2 のコマンドを実行します。Windows の PowerShell でも同じコマンドで動きます(パスの区切りは `/` でも `\` でもよい)。 既定の設定(25
エポック)で、テスト用の正解率は 98 % 前後になります。配布の重みの正解率は 98.1 % です。

## 8. 提出物と評価

1. 提出物: `src/`(拡張した `nn_core` を含む)、学習した重み `model_weights.npz`(学習曲線の図は任意)。
2. 評価基準:
   1. 段階 1 のユニットテスト(`pytest -m stage1`)がすべて通ること。
   2. 4 のコマンドラインのとおりに動き、仕様どおりの表示・ npz を出力すること。スモークテスト(`pytest -m stage2`)がすべて通ること。
      (ひな形に従ったかどうかは問わない)
   3. `loss` を指定しない `MLP` が、課題 2 と同じに動くこと(後方互換)。
   4. 既定の設定で、テスト用の正解率が 98 % 前後になること。

## 9. 発展課題(任意)

学習データの使い方を変えて、正解率・学習時間・収束の速さがどう変わるかを調べよう。

まず、今の `nn_core` の更新のしかたを確認しておきます。`MLP.train` は、学習用のサンプルを **決まった順番で 1 件ずつ**
使って重みを更新します。これは **逐次更新(オンライン学習)** で、課題 2 の README で説明したとおり、確率的勾配降下法(SGD)とは区別します。 サンプルを
**毎エポックランダムに選ぶ・順番を入れ替える** と SGD になり、**B 件の勾配を平均してから 1 回更新する** とミニバッチ学習になります。

ランダムに選ぶ処理には、重みの初期化と同じシードから作った乱数生成器(`np.random.default_rng(seed)`)を使いましょう。
そうすれば、同じシードで毎回同じ結果を再現できます。

1. **毎エポック、学習データからランダムに n 件を選んで学習する**(例 `--subset N`)。
   - 1 エポックの時間が短くなります。n を 500 ・ 2,000 ・ 5,000 ・ 12,665 と変えて、正解率と学習時間の関係を調べよう。
   - n = 12,665 で、選ぶ代わりに順番を入れ替えるだけにすると、決まった順番(今の形)と結果は変わるだろうか。
2. **ミニバッチ**: B 件の勾配を平均してから、1 回重みを更新する(例 `--batch-size B`)。
   - `MLP.compute_gradients` は 1 件ずつ勾配を求めて各ニューロンの `grad_weights`・`grad_bias` に入れるので、B
     件分を足し合わせてから B で割り、`optimizer.step` を呼べばよい。
   - B = 1(今の形)・ 8 ・ 32 ・ 128
     で、正解率・学習時間・収束の速さ(何エポックで正解率が落ち着くか)を比べよう。学習率も合わせて変える必要があるかもしれない。

オプションの名前は、課題 2 の書き方(`--learning-rate` のように単語を `-` でつなぐ)に合わせてください。

## 10. この課題で使う API

### NumPy

| API | 説明 | 例 |
| --- | --- | --- |
| `np.exp(o - np.max(o))` | softmax のオーバーフローを防ぐ(最大値を引いてから exp) |  |
| `np.log(a)`、`np.sum(a)` | 自然対数、総和 |  |
| `np.ones_like(a)` | `a` と同じ shape の、1 で埋めた配列 | `np.ones_like([2.0, -1.0])` → `[1.0, 1.0]` |
| `np.eye(n)[labels]` | 単位行列の行を選ぶ(one-hot になる) | `np.eye(2)[[1, 0]]` → `[[0, 1], [1, 0]]` |
| `np.argmax(a, axis=1)` | 行ごとに、最大の要素の位置 | `np.argmax([[0.2, 1.5], [3.0, -1.0]], axis=1)` → `[1, 0]` |
| `np.mean(a == b)` | 一致した割合 |  |
| `W.T`、`a.astype(np.float32)` | 転置、型の変換 |  |
| `np.savez(f, **arrays)`、`np.load(path)` | npz の書き出しと読み込み。`with np.load(path) as data:` とし、`data["layer_0_weights"]` で取り出す |  |
| `np.errstate(over="raise")` | `with` の中で、オーバーフローを例外にする(テストで使用) |  |

### Python

| API | 説明 |
| --- | --- |
| `time.perf_counter()` | 経過時間を測る(1 エポックの時間の表示に使える) |
| `pathlib.Path` | OS によらずパスを扱う |
| `print(..., file=sys.stderr)`、`sys.exit(main())` | エラーのメッセージを標準エラー出力に表示する、終了コードを返す |
