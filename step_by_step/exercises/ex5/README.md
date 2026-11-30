# 課題 5: 配布の重みを初期値にした再学習

## 1. 目的

- 配布の重み(49 画素すべてで学習した重み)を初期値にし、**回路で使う画素の重みだけを更新して** 学習し直す(再学習)。
- そのために、`nn_core` の最適化手法に、一部の重みを固定する `MaskedOptimizer` を加える。
- 3 入力・ 6 入力で再学習し、正解率が再学習の前からどれだけ変わるかを比べる。
- 再学習した重みを課題 3 で抵抗値の表にして、ハード担当に渡す(CP2-1)。

この課題はマイルストーン 2 の課題です。
課題 4 の続きで、課題 4 で作った部品をそのまま使います。

## 2. 背景

### 2.1 枝刈りすると正解率が下がる

配布の重みは、49 画素すべてを使って学習したものです。
回路では 3 画素(または 6 画素)しか使わないので、ほかの画素の重みを 0 にします(**枝刈り**)。
枝刈りした重みは、残りの画素の重みとの組み合わせで調整されたものではないので、不足した画素の分だけ誤差が出て、正解率が下がります。

| 入力 | 使う画素(`--pixels`) | 配布の重みを枝刈りしたときのテスト用の正解率 |
| --- | --- | --- |
| 3 入力 | `23,24,31` | 78.8 %(2,115 枚中 1,667 枚) |
| 6 入力 | `16,19,23,24,31,32` | 94.9 %(2,115 枚中 2,007 枚) |
| (参考)49 画素 | なし | 98.1 %(2,115 枚中 2,075 枚) |

### 2.2 再学習: 使う画素の重みだけを更新する

**再学習** は、学習済みの重みを初期値にして学習を続けることです。
ここでは、使わない画素の重みを 0 に固定したまま、使う画素の重み(と、バイアス・出力層の重み)だけを更新します。
使う画素の重みが、使わない画素の分を補うように変わるので、回路の形(使う画素)を変えずに正解率を上げられます。

使わない画素の重みを固定するには、勾配に **マスク** $M$ を掛けてから更新します。

$$ W \leftarrow W - \eta \left( \frac{\partial L}{\partial W} \odot M \right) $$

- $M$ は、使う画素の重みが 1、使わない画素の重みが 0 の配列です。
  $\odot$ は要素ごとの積です。
- 初期値は引数で指定された重みで、**使わない画素の重みは学習を始める前に 0 にします**。
  マスクが 0 の重みは更新されないので、最後まで 0 のままです。
- 損失は課題 4 と同じ softmax と交差エントロピー、学習率は $\eta$ = 0.001 です。

#### なぜ更新のたびにマスクを掛けるのか

重みが 0 でも、勾配は 0 になりません。
重み $w_{ji}$(画素 i → 隠れニューロン j)の勾配は

$$ \frac{\partial L}{\partial w_{ji}} = \delta_j \, x_i $$

で、重みの値ではなく入力 $x_i$ で決まります。
使わない画素でも入力が 1 なら、勾配は 0 ではないので、そのまま更新すると重みが 0 から動いてしまいます。
初期値を 0 にするだけでは足りず、**1 回の更新ごとに** 勾配にマスクを掛ける必要があります。

### 2.3 マスクの向き

`nn_core` では **`get_weights()` の W と同じ (隠れニューロン数, 画素の数) = (2, 49)** の向きで扱います。
`M[j, i]` は画素 i → 隠れニューロン j の重みのマスクで、使う画素の **列** が 1 になります。
npz との向きの違いは、課題 4 の `weights_io.py` と同じです。

### 2.4 Decorator で最適化手法に機能を足す

`nn_core` では、MLP が「何を最小化するか(損失と勾配)」を、Optimizer が「勾配を使ってパラメータをどう動かすか」を担当します(課題 2)。
MLP を変えずに Optimizer を差し替えられるので、**既存の Optimizer を包んで、マスクを掛ける機能だけを足す** Optimizer を作ります。
このように、ほかのオブジェクトを包んで同じ使い方のまま機能を足す設計を **Decorator** と呼びます。

```python
optimizer = MaskedOptimizer(GradientDescent(0.001), [mask, None])
mlp.train(x_train, targets, 5, optimizer)   # MLP も GradientDescent も変えなくてよい
```

`MaskedOptimizer` は勾配にマスクを掛けるだけで、実際の更新(学習率を掛けて引く)は包んだ `GradientDescent` が行います。

#### クラス図

`nn_core` のクラスと、課題 5 で加える `MaskedOptimizer` の関係です。
この課題で使う属性・メソッドだけを示しています。
GitHub や、Mermaid に対応したエディタ(VS Code の拡張機能など)で開くと図として表示されます。

```mermaid
classDiagram
    direction LR
    class MLP {
        +list~Layer~ layers
        +neurons() Iterator~Neuron~
        +get_weights() list
        +set_weights(params)
        +compute_gradients(x, y) float
        +train(inputs, targets, epochs, optimizer) list
    }
    class Layer {
        +int num_neurons
        +int num_inputs
        +list~Neuron~ neurons
        +get_weights() tuple
    }
    class Neuron {
        +ndarray weights
        +float bias
        +ndarray grad_weights
        +float grad_bias
    }
    class Optimizer {
        <<abstract>>
        +step(mlp)*
    }
    class GradientDescent {
        +float learning_rate
        +step(mlp)
    }
    class MaskedOptimizer {
        <<課題 5 で追加>>
        +Optimizer optimizer
        +list masks
        +step(mlp)
    }
    MLP "1" *-- "1..*" Layer : layers
    Layer "1" *-- "1..*" Neuron : neurons
    Optimizer <|-- GradientDescent : 継承
    Optimizer <|-- MaskedOptimizer : 継承
    MaskedOptimizer o-- "1" Optimizer : 包む
    MLP ..> Optimizer : train が step を呼ぶ
```

図の読み方と、実装の手がかりです。

- `MaskedOptimizer` は `Optimizer` を **継承** します。
  `step(mlp)` を持つので、`GradientDescent` と同じように `MLP.train` に渡せます。
- 同時に、別の `Optimizer`(例 `GradientDescent`)を属性 `optimizer` に **持ちます**(包む)。
  継承と保持の両方の線があるのが Decorator の形です。
- `MLP.train` は、1 サンプルごとに `compute_gradients` で各 `Neuron` の `grad_weights`・`grad_bias` を求め、`optimizer.step(mlp)` を呼びます。
  `MaskedOptimizer` を渡すと、`MaskedOptimizer.step` → 包んだ `GradientDescent.step` の順に呼ばれます。
- `MaskedOptimizer.step(mlp)` の中では、`mlp.layers` → `layer.neurons` とたどり、各 `Neuron` の `grad_weights` にマスクの行を掛けてから、`self.optimizer.step(mlp)` を呼びます。
  `weights` や `bias` は直接変えません(変えるのは包んだ `Optimizer` です)。
- `masks[k]` は `mlp.layers[k]` 用のマスクで、shape は `(layer.num_neurons, layer.num_inputs)` です。
  `masks[k][j]` が、`mlp.layers[k].neurons[j].grad_weights` に掛ける行です。
  `masks[k]` が `None` の層は、何も掛けません。

## 3. 課題の内容と進め方

2 段階で進めます。

| 段階 | 内容 | テスト |
| --- | --- | --- |
| 段階 1 | 自分の `nn_core` の `optimizer.py` に `MaskedOptimizer` を加える | ユニットテスト(配布)`pytest -m stage1` |
| 段階 2 | 配布の重みを初期値にし、`--pixels` の画素の重みだけを再学習するスクリプトを作る | スモークテスト(配布)`pytest -m stage2` |

### 3.1 準備: 課題 4 の部品を差し替える

この課題のディレクトリには、課題 4 で作った部品の中身がありません(置き場所に `README.txt` だけがあります)。
自分の課題 4 のものをコピーしてください。

| コピー元(課題 4) | コピー先(課題 5) | 内容 |
| --- | --- | --- |
| `ex4/src/nn_core/*.py` | `src/nn_core/` | 課題 4 で拡張した `nn_core`(恒等関数、softmax と交差エントロピー) |
| `ex4/src/classifier.py` | `src/` | `one_hot`・`predict_classes`・`accuracy` |
| `ex4/src/weights_io.py` | `src/` | `save_weights`・`load_weights`(重みの書き出しと読み込み) |

```powershell
# PowerShell の例(ex4 と ex5 が同じフォルダにある場合)。ex5/ で実行する
Copy-Item ..\ex4\src\nn_core\*.py src\nn_core\
Copy-Item ..\ex4\src\classifier.py, ..\ex4\src\weights_io.py src\
```

コピーしないままテストを実行すると、pytest は「`src/nn_core/__init__.py` がありません」のように表示して止まります。

**データセット。
** 次のファイルは課題のファイルに含まれていません(データセットとして別に配布します)。
課題 4 と同じものです。
次の場所に置いてください。

| ファイル | 置く場所 | 使うところ |
| --- | --- | --- |
| `mnist.npz`(MNIST、約 11 MB) | `ex5/` | 再学習(`main.py` の `--data` の既定値)、スモークテスト |
| `cp1_3in_8patterns.csv`・`cp2-1_3in_7patterns.csv`・`cp2_7x7_0.csv`・`cp2_7x7_1.csv`(Pico 用のテストベクタ) | `ex5/tests/data/` | 推論ツール `predict.py`(5.2) |

```text
ex5/
  mnist.npz                     ← ここに置く
  model_weights.npz             (同梱。配布の重み)
  tests/data/
    cp1_3in_8patterns.csv       ← ここに置く(4 つとも)
    cp2-1_3in_7patterns.csv
    cp2_7x7_0.csv
    cp2_7x7_1.csv
    model_weights.npz           (同梱。テスト用の配布の重み)
```

```powershell
# PowerShell の例(課題 4 で置いたものをコピーする場合)。ex5/ で実行する
Copy-Item ..\ex4\mnist.npz .
Copy-Item ..\ex4\tests\data\*.csv tests\data\
```

`mnist.npz` がないと、MNIST を使うテスト(スモークテスト)はスキップ(SKIPPED)になります(合格に見えるので注意)。
テストベクタの CSV はテストでは使いませんが、5.2 の推論ツールで使います。

### 3.2 段階 1: MaskedOptimizer

`templates/nn_core_additions.py` に、`MaskedOptimizer` のひな形(名前・引数・ docstring と処理の短いコメント)と、`__init__.py` の変え方を書いてあります。
`src/nn_core/optimizer.py` の `GradientDescent` の後ろに写して実装し、`__init__.py` から `from nn_core import MaskedOptimizer` で import できるようにしてください。
名前・引数は 4.1 のとおりにします(ユニットテストがこの名前で呼びます)。
ほかのクラスとの関係は、2.4 のクラス図を見てください。

```bash
pytest -m stage1 -v
```

### 3.3 段階 2: 再学習のスクリプト

#### 用意した部品(完成品。中身は変えなくてよい)

課題 4 と同じものです。

| ファイル | 内容 |
| --- | --- |
| `src/mnist_data.py` | データの読み込みと前処理(`load_dataset`) |
| `src/plot.py` | 学習曲線の図(`plot_learning_curve`) |
| `src/predict.py` | 推論ツール(5.2)。`--pixels` の文字列を画素の番号のリストにする `parse_pixels` も入っている(`main.py` の `parse_args` が使う) |

#### 自分で作るもの(ひな形は例。従わなくてよい)

| ファイル | 内容 | 状態 |
| --- | --- | --- |
| `src/masking.py` | `--pixels` から入力層の重みのマスクを作る `input_weight_mask`、初期値の使わない画素の重みを 0 にする `prune_input_weights` | ひな形 |
| `src/main.py` | コマンドライン引数の解析 `parse_args`(完成品)、MLP を作る `build_mlp`、初期値の設定 `set_initial_weights`、再学習と記録 `train_and_evaluate`、全体の流れ `main` | ひな形 |

課題 4 と同じく、ひな形は **例として示すだけなので、従わなくてかまいません**。
ファイルの分け方・関数の名前・引数は自由に変えてよいです。
**段階 2 の評価に使うのは、コマンドラインの動作と、出力(表示・ npz)だけ** です(4.2〜4.4)。
`masking.py` → `main.py` の順に進めると、前の関数を使って後の関数を作れます。
`build_mlp`・`train_and_evaluate` は、課題 4 の `main.py` のものとほとんど同じです。

### 3.4 進め方の例

1. 3.1 の準備をして、`pytest -v` を実行する。
   段階 1 のテストとスモークテストが失敗することを確かめる。
2. 段階 1 を実装し、`pytest -m stage1 -v` がすべて通ることを確かめる。
3. 段階 2 の `masking.py`・`main.py` を実装する。
   自分で小さな例(例: 4 画素・ 2 ニューロンのマスク)を作って確かめながら進めるとよい。
4. `pytest -v` がすべて通ることを確かめる。
5. 既定の設定で 3 入力・ 6 入力を再学習し、正解率の推移を比べる(4.3)。
6. 推論ツールで、再学習の前と後の判定を比べる(5.2)。
7. 再学習した重みを課題 3 で抵抗値の表にして、ハード担当に渡す(5.1)。

## 4. 要件

### 4.1 段階 1 で加えるもの(名前・引数は変えないこと)

#### `optimizer.py`: `MaskedOptimizer(optimizer, masks)`

`Optimizer` を継承し、別の `Optimizer` を包みます(Decorator)。

| 名前 | 内容 |
| --- | --- |
| 引数 `optimizer` | 包む最適化手法(例 `GradientDescent(0.001)`)。実際の更新はこれが行う |
| 引数 `masks` | 層ごとのマスクのリスト(入力に近い層から順、**長さは MLP の層の数**)。各要素は、その層の `W`(`Layer.get_weights()` の `W`)と **同じ shape (ニューロン数, 入力の数)** の 0 / 1 の配列か、`None`(その層はマスクしない) |
| `step(mlp)` | 各ニューロンの `grad_weights` にマスクの行を掛けてから、包んだ `optimizer.step(mlp)` を呼ぶ。戻り値なし |

- マスクが 0 の重みは **更新しない**(今の値のまま。
  0 の重みなら 0 のまま)。
  マスクが 1 の重みは、包んだ Optimizer だけのときと同じだけ更新する。
- **バイアスにはマスクを掛けない**(包んだ Optimizer のとおりに更新する)。
- マスクがすべて 1、または `None` の層は、包んだ Optimizer と同じ動きになる。
- `masks` の長さが層の数と違う、またはマスクの shape がその層の `W` と違うときは `ValueError`(メッセージは英語)。
  このときは重みを変えない。

[49, 2, 2] の MLP で画素 23 ・ 24 ・ 31 だけを更新する例:

```python
mask = np.zeros((2, 49))
mask[:, [23, 24, 31]] = 1.0                      # 使う画素の列を 1 にする(2.3)
optimizer = MaskedOptimizer(GradientDescent(0.001), [mask, None])  # 出力層はマスクしない
```

### 4.2 コマンドライン

`ex5/` ディレクトリで実行します。
課題 4 の `main.py` と同じ書き方です。

```bash
python src/main.py --weights model_weights.npz --pixels 23,24,31 --out retrained_3in.npz
python src/main.py --weights model_weights.npz --pixels 16,19,23,24,31,32 --out retrained_6in.npz
```

| 引数 | 説明 | デフォルト |
| --- | --- | --- |
| `--data` | MNIST の npz(課題 4 と同じ) | `mnist.npz` |
| `--weights` | 初期値の重みの npz(配布の重みと同じ 4 つのキー)。**省略すると、`--seed` の乱数の初期値から学習する** | なし(乱数の初期値) |
| `--pixels` | 再学習する画素の番号(コンマ区切り、0〜48、**課題 3 と同じ書き方**)。ほかの画素の入力層の重みは 0 にして、0 のまま固定する | なし(49 画素すべて。マスクなしの追加学習) |
| `--epochs` | エポック数 | `5` |
| `--learning-rate` | 学習率 | `0.001` |
| `--seed` | 乱数の初期値のシード(`--weights` を省略したときだけ使う) | `0` |
| `--out` | 再学習した重みを書き出す npz | `retrained_weights.npz` |
| `--plot` | 学習曲線の図(PNG)。**任意**: 指定したときだけ図を保存する | なし(図を作らない) |

- 配布の重み `model_weights.npz` は `ex5/` に置いてあります(課題 3 のものと同じ。
  `tests/data/` にも同じものがあり、テストはそちらを使います)。
  `--out` に `model_weights.npz` を指定して上書きしないよう注意してください。
- ネットワークは課題 4 と同じ [49, 2, 2](隠れ層 ReLU、出力層 identity、損失 softmax と交差エントロピー)に固定です。
  学習用のデータは全件(12,665 件)を、課題 4 と同じ決まった順番で使います。
- **使わない画素の重みは、学習を始める前に 0 にします**(`--weights` を省略して乱数の初期値から始める場合も同じ)。
- 隠れ層 → 出力層の重みと、バイアスにはマスクを掛けません。
- `--data`・`--weights` のファイルがない・読めないときは、英語のメッセージを標準エラー出力に表示して、終了コード 0 以外で終わります(Python のトレースバックを出さない)。
  `--pixels` の誤り(範囲外・重複・数字でない)は `parse_args` が見つけます。
- エポック数の目安は講義を参照してください。

### 4.3 表示

最初に、**再学習の前(エポック 0)** の学習用・テスト用の正解率を表示します。
続けて、エポックごとに、学習用の損失(そのエポックの平均)と、学習用・テスト用の正解率を 1 行に表示します。
最後に、テスト用の正解率を **`Test accuracy: <0〜1 の値>` で始まる 1 行** で表示します。
スモークテストは、`Epoch 0/` で始まる行の `test_acc:` と、`Test accuracy:` の行を読みます。
表示は英語にします。

```text
layers=[49, 2, 2]  activation=relu (out: identity)  loss=softmax_cross_entropy  init=model_weights.npz  pixels=23,24,31  lr=0.001  epochs=5  train=12665  test=2115
Epoch   0/5  train_acc: 0.7635  test_acc: 0.7882  (before retraining)
Epoch   1/5  loss: 0.xxxxxx  train_acc: 0.xxxx  test_acc: 0.xxxx  (0.4s)
...
Epoch   5/5  loss: 0.xxxxxx  train_acc: 0.xxxx  test_acc: 0.xxxx  (1.8s)
Test accuracy: 0.xxxx (xxxx/2115)
Saved weights: retrained_3in.npz
```

1 エポックの時間は課題 4 と同じく 1 秒前後が目安です(PC によって変わります)。

### 4.4 出力するファイル

**重み(`--out`)** は、課題 4 と同じく、配布の重みと **同じ 4 つのキー・同じ形・同じ型(float32)** の npz にします(`weights_io.py` の `save_weights` を使えばよい)。
**`--pixels` で指定しなかった画素の `layer_0_weights` の行は、ちょうど 0** になります。

**学習曲線(`--plot`)** は任意です(課題 4 と同じ)。

## 5. 再学習した重みを使う

### 5.1 課題 3 で抵抗値の表にして、ハード担当に渡す

再学習した重みは、課題 3 の `--weights` にそのまま渡せます。
**再学習のときと同じ `--pixels` を渡してください**。
同じ画素の表ができます。

```bash
cd ../ex3
python src/main.py --weights ../ex5/retrained_3in.npz --pixels 23,24,31 --out resistors_3in_retrained.csv
```

3 入力の表を、ハード担当の **CP2-1** に渡します(目安: 4 コマ目)。
回路の判定が、ソフトの判定(5.2)と一致すれば、マイルストーン 2 の 1 つ目が完成です。

### 5.2 推論ツール predict.py で判定を調べる

課題 4 の推論ツールを使うと、Pico 用のテストベクタごとに、出力層の値と判定を表示できます(使い方・列の意味は課題 4 の README の 5.2)。
同じテストベクタで、**再学習の前(配布の重み)と後(再学習した重み)の判定** を比べてみましょう。
テストベクタの CSV は、3.1 のとおり `tests/data/` に置いておきます。

```bash
python src/predict.py --weights model_weights.npz --pixels 23,24,31 --testvecs tests/data/cp1_3in_8patterns.csv
python src/predict.py --weights retrained_3in.npz --pixels 23,24,31 --testvecs tests/data/cp1_3in_8patterns.csv
```

> **考えてみよう:** 3 入力の 8 パターン(`cp1_3in_8patterns.csv`)のうち、再学習でどれの判定が変わるだろうか。
> 再学習の前に予想してから確かめよう。
> なぜそのパターンが変わるのか(学習用のデータで、そのパターンの ‘0’ と ‘1’ はどちらが多いか)も考えてみよう。

**CP2 では、推論ツールで「ソフトの判定」を出します。
** Pico に置いた CSV(`cp2-1_3in_7patterns.csv`・`cp2_7x7_0.csv`・`cp2_7x7_1.csv` など)を `--testvecs` に、回路で使う画素を `--pixels` に指定し、回路の判定(LED)と `pred` を `id` ごとに比べます(`id` は Pico の `[n/N]` の n と同じ)。

## 6. テストについて

| ファイル | 内容 | マーカー |
| --- | --- | --- |
| `tests/test_masked_optimizer.py` | 段階 1 のユニットテスト(マスクが 0 の重みは変わらない、1 の重みは包んだ Optimizer と同じ、バイアスは更新される、包む Optimizer を差し替えられる、形が合わないとエラー) | `stage1` |
| `tests/test_smoke.py` | 段階 2 のスモークテスト(`main.py` を実行して大まかな動作を確かめる) | `stage2` |

どのテストも完成品です。
変更しないでください。
各テストの docstring に「条件」と「期待」が書いてあります。

### 6.1 段階 1 のユニットテスト

小さな [3, 2, 2] の MLP で、入力 0 を「使わない画素」として確かめます。
重みが 0 でも入力が 1 なら勾配は 0 にならないこと(2.2)を前提に、 `step` の後も重みが変わらないことを確かめます。
勾配を記録するだけのテスト用の Optimizer を包んで、マスクを掛けた勾配が包んだ Optimizer に渡ることも確かめます。

### 6.2 段階 2 のスモークテスト

`tests/test_smoke.py` は、配布の重み(`tests/data/model_weights.npz`)を初期値にし、**3 入力(`--pixels 23,24,31`)で 1 エポックだけ** 再学習して、次を確かめます。

- 終了コード 0 で終わり、`Epoch 0/1 ... test_acc: ...` と `Test accuracy: ...` の行を表示する。
- 重みの npz が、4.4 の 4 つのキー・形・ float32 になっている。
- **画素 23 ・ 24 ・ 31 以外の入力層の重みが、ちょうど 0**。
- 画素 23 ・ 24 ・ 31 の重みと、出力層の重み・バイアスが、配布の重みから変わっている。
- 再学習の前の正解率が、配布の重みを枝刈りしたときの 0.7882(1,667 / 2,115)と同じ。
- テスト用の正解率が、**再学習の前より上がり、0.90 以上**。
- 書き出した npz をテストの側で `nn_core` に読み戻すと、表示した正解率と同じになる。
- `--weights` を省略しても動き、そのときも使わない画素の重みがちょうど 0。
- `--weights` のファイルがないと、トレースバックを出さずにエラーで終わる。

> **注意: スモークテストは、大まかな動作だけを確かめます。
> ** 5 エポックの結果や 6 入力の結果、`masking.py` の関数を 1 つずつは確かめません。
> 自分で小さな例を作って確かめてください。

### 6.3 テストが誤りを見つけるか

書いた実装をわざと間違えて、テストが失敗するかを見ると、テストが何を確かめているかが分かります(確かめたら元に戻すこと)。
例えば:

- マスクを初期値にだけ掛けて、更新では掛けない(`MaskedOptimizer` を使わない)
- バイアスにもマスクを掛ける、出力層の重みにもマスクを掛ける
- マスクの向き(画素と隠れニューロン)を逆にする
- 画素の番号を (行, 列) で取り違える
- 初期値の使わない画素の重みを 0 にしない
- `MaskedOptimizer` が、包んだ Optimizer に処理を渡さずに自分で更新する

## 7. 実行方法

### 準備

```bash
python -m pip install numpy matplotlib pytest
```

3.1 のとおり、課題 4 の `nn_core`・`classifier.py`・`weights_io.py` をコピーし、データセット(別に配布)の `mnist.npz` を `ex5/` に、テストベクタの CSV(4 つ)を `ex5/tests/data/` に置きます。

### テスト

`ex5/` ディレクトリで実行します。

```bash
cd ex5
pytest -v              # すべて
pytest -m stage1 -v    # 段階 1 のユニットテストだけ
pytest -m stage2 -v    # 段階 2 のスモークテストだけ
```

課題 4 のテストを `tests/ex4/` にコピーして `pytest tests/ex4` を実行すると、`MaskedOptimizer` を加えた後も課題 4 と同じに動くことを確かめられます(`test_smoke.py` は課題 4 の `main.py` を実行するので、コピーしない)。

### 再学習

4.2 のコマンドを実行します。
Windows の PowerShell でも同じコマンドで動きます。

**`--weights` を省略すると、乱数の初期値から学習します。
** 配布の重みから始めた場合と、正解率・その推移を比べてみましょう(`--seed` を変えると結果が変わるかも試してみよう)。

## 8. 提出物と評価

1. 提出物: `src/`(`MaskedOptimizer` を加えた `nn_core` を含む)、再学習した重み(3 入力 `retrained_3in.npz`・ 6 入力 `retrained_6in.npz`)、3 入力の抵抗値の表(課題 3 で作ったもの)。
2. 評価基準:
   1. 段階 1 のユニットテスト(`pytest -m stage1`)がすべて通ること。
   2. 4 のコマンドラインのとおりに動き、仕様どおりの表示・ npz を出力すること。
      スモークテスト(`pytest -m stage2`)がすべて通ること。
      (ひな形に従ったかどうかは問わない)
   3. 再学習した重みで、使わない画素の重みがちょうど 0 で、テスト用の正解率が再学習の前より上がること。

## 9. 発展課題(任意)

### 学習率を比べる

学習率を **0.01 ・ 0.001 ・ 0.0001** と変えて再学習し、エポックごとの正解率の推移と、最後の正解率を比べよう。
3 入力と 6 入力の両方で、10 エポック程度学習して比べるとよい。

```bash
python src/main.py --weights model_weights.npz --pixels 16,19,23,24,31,32 --learning-rate 0.01 --epochs 10 --out lr001_6in.npz
```

再学習では、学習済みの重みを壊さないよう、最初から学習するときより学習率を小さくするのが一般的です(**ファインチューニング**)。

- 学習率が大きいと、正解率が早く上がるだろうか。
  エポックを重ねると、正解率は安定するだろうか。
- 学習率が小さいと、何エポックで正解率が落ち着くだろうか。
- 3 入力と 6 入力で、学習率の影響に違いはあるだろうか。
  それはなぜだろうか。

`--plot` で学習曲線の図を描くと比べやすくなります。

## 10. この課題で使う API

### NumPy

| API | 説明 | 例 |
| --- | --- | --- |
| `np.zeros((2, 49))`、`np.ones(...)` | 0 / 1 で埋めた配列 |  |
| `a[:, [23, 24, 31]] = 1.0` | 指定した列(複数)に代入する | `m = np.zeros((2, 4)); m[:, [1, 3]] = 1` → `[[0, 1, 0, 1], [0, 1, 0, 1]]` |
| `a * b` | 要素ごとの積(⊙)。shape が同じ配列どうし、または行と同じ長さのベクトル | `np.array([2., 3.]) * [0, 1]` → `[0., 3.]` |
| `a.shape` | 配列の形(タプル) | `np.zeros((2, 49)).shape` → `(2, 49)` |
| `np.delete(a, [23, 24, 31], axis=0)` | 指定した行を除いた配列(使わない画素の行を取り出す。テストで使用) |  |
| `np.count_nonzero(a)` | 0 でない要素の数 |  |

### Python

| API | 説明 |
| --- | --- |
| `class MaskedOptimizer(Optimizer):` | 継承。`step` を実装すれば、`GradientDescent` と同じように `MLP.train` に渡せる |
| `zip(layer.neurons, mask)` | ニューロンとマスクの行を 1 つずつ組にする |
| `raise ValueError(...)` | 引数の誤りを知らせる |
