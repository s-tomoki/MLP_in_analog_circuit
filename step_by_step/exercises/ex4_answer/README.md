# 課題 4 解答(講師用): nn_core の拡張と MNIST の ‘0’ と ‘1’ の学習

学生には配布しない。学生向けの説明は [`../ex4/README.md`](../ex4/README.md)。

## 1. 構成

```text
ex4_answer/
  README.md                  この文書
  mnist.npz                  (git では管理しない。../../mnist/data/mnist.npz をコピーして置く)
  src/
    nn_core/                 ex2_answer の nn_core に段階 1 を加えたもの
    mnist_data.py            講師の部品(ex4/ と同じ)
    plot.py                  講師の部品(ex4/ と同じ)
    classifier.py            one_hot・predict_classes・accuracy(ex4/ では accuracy だけ完成品、ほかはひな形)
    weights_io.py            weights_to_arrays・arrays_to_weights・save_weights・load_weights(ex4/ と同じ完成品)
    main.py                  学習スクリプト(ex4/ ではひな形。parse_args だけ完成品)
    predict.py               推論ツール(講師の部品、ex4/ と同じ。7 章)
  tests/
    conftest.py              ex4/ と同じ
    test_nn_core_ext.py      段階 1 のユニットテスト(ex4/ と同じ、31 件)
    test_mnist_data.py       講師の部品のテスト(ex4/ と同じ、14 件)
    test_smoke.py            スモークテスト(ex4/ と同じ、5 件)
    test_predict.py          推論ツールのテスト(ex4/ と同じ、18 件)
    test_answer.py           講師用の追加のテスト(16 件、配布しない)
    compat/                  ex2_answer のテスト(後方互換の確認、75 件)
    data/model_weights.npz   配布の重み(model/mlp_in_keras/model_analysis_pooled_bin_01 と同じファイル。ex4/ にも置く)
    data/*.csv               Pico 用のテストベクタ(git では管理しない。mlp_test_vectors.zip の pico/ から置く。ex4/ にも置く)
    data/key/                テストベクタの正解表(git では管理しない。zip の key/ から置く。ex4/ には置かない)
```

配布用の `ex4/` との違いは、`src/nn_core/` に中身がある・`classifier.py`(`one_hot`・`predict_classes`)と
`main.py` が実装済み・ `tests/test_answer.py`・`tests/compat/`・`tests/data/key/`
がある・`templates/` がない(解答は `src/nn_core/` そのもの)、の 4 点。

### 1.1 nn_core に加えたもの(段階 1)

| ファイル | 加えたもの |
| --- | --- |
| `activation.py` | `identity(u)`・`identity_derivative(u)`、`_ACTIVATIONS` に `"identity"` |
| `loss.py` | `softmax(o)`・`softmax_cross_entropy(pred, target)`・`softmax_cross_entropy_grad(pred, target)`、`_LOSSES` と `get_loss(name)` |
| `mlp.py` | `MLP(..., loss="squared_error")`。属性 `loss`・`loss_fn`・`loss_grad`。`compute_gradients` が `loss_fn`・`loss_grad` を使う |
| `__init__.py` | 上の関数を export |
| `neuron.py` | docstring に `"identity"` を加えただけ |

損失はコンストラクタの引数で選ぶことにした。`compute_gradients`・`train_step`・`train` は位置引数
`l2_lambda, l1_lambda` を持つので、ここに足すと引数の順番を間違えやすく、3 つのメソッドに同じ引数を通す必要もある。活性化関数を名前で選ぶ
`get_activation` に合わせて、損失も名前で `(損失, 勾配)` の組を選ぶ `get_loss` にした(損失は ex2
で関数として書かれているので、基底クラスは作らない)。

`softmax_cross_entropy` は、$\log p_k = (o_k - \max o) - \log \sum_j e^{o_j - \max o}$
で計算する。$p$ から log を取ると、出力の差が大きいとき $0 \times \log 0 = \mathrm{nan}$ になるため。この性質はテスト
`test_softmax_cross_entropy_with_large_outputs_is_finite` で確かめる(指示書にはない追加。学生向け README の
2.2 とひな形に、log-sum-exp の式を書いてある)。

### 1.2 ex2 との関係

学生に配布した ex2(`ex2_new.zip`)は、このリポジトリにあった ex2 より新しく、L1 正則化(`l1_lambda`)が加わっていた。 この PR で
`ex2/` を配布版に置き換え、`ex2_answer/` に L1 の実装とテストの解答を加えた(75 件すべて合格。配布版 ex2 の README
に書いてある件数と一致)。ex4_answer の nn_core はこれを土台にしている。

指示書は「ex1 ・ ex2 のテスト」を後方互換の確認に使うとしているが、**ex1 のテストは ex2 の nn_core では通らない**(28 件失敗)。 ex2 で
`Neuron`・`Layer`・`MLP` の活性化関数の既定値が `"step"` から `"sigmoid"` に変わったためで、ex4 の拡張とは関係ない。ex1
から引き継いだ部分(`test_mlp.py` など)は ex2 のテストに入っているので、`tests/compat/` には ex2_answer のテストだけを入れた。

## 2. 既定のシードと探索の結果

学習率 0.01 ・[49, 2, 2](隠れ層 ReLU、出力層 identity、softmax と交差エントロピー)・学習用の全件(12,665 件、決まった順番)で、
シード 0〜49 を 5 エポックずつ学習した。

|  | 1 エポック後のテスト正解率 | 5 エポック後のテスト正解率 |
| --- | --- | --- |
| 最小(シード) | 0.9721(49) | 0.9801(17) |
| 中央値 | 0.9792 | 0.9820 |
| 最大(シード) | 0.9835(33) | 0.9844(47) |
| 90 % を超えたシード | 50 / 50 | 50 / 50 |

**どのシードでも 5 エポックで 90 % を大きく超えた** ので、条件を満たす最小のシード **0** を既定値にした (`main.py` の
`DEFAULT_SEED`)。初期化は ex1 ・ ex2 のまま(重みは標準正規分布、バイアスは 0〜1 の一様分布)で、 49 入力でも dying ReLU
は起きなかった。

### 2.1 既定値で 25 エポック学習したとき

`python src/main.py`(シード 0、学習率 0.01、25 エポック)の結果。

| エポック | 学習用の損失 | 学習用の正解率 | テスト用の正解率 |
| --- | --- | --- | --- |
| 1 | 0.112439 | 0.9753 | 0.9806 |
| 2 | 0.066912 | 0.9771 | 0.9820 |
| 3 | 0.063941 | 0.9772 | 0.9816 |
| 4 | 0.062558 | 0.9778 | 0.9816 |
| 5 | 0.061752 | 0.9780 | 0.9816 |
| 10 | 0.060049 | 0.9786 | 0.9820 |
| 15 | 0.059137 | 0.9787 | 0.9816 |
| 20 | 0.058362 | 0.9789 | 0.9825 |
| 25 | 0.057686 | 0.9790 | **0.9825**(2,078 / 2,115) |

配布の重みのテスト正解率は 0.9811(2,075 / 2,115)で、**同程度(3 枚多い)**。2 エポック目以降、テスト正解率は 0.9816〜0.9825
の間でほぼ変わらない。7×7 二値の ‘0’ / ‘1’ の正解率の上限は 98.6 %。

### 2.2 学習の時間

Intel Core Ultra 9 285K ・ Linux ・ Python 3.12 ・ NumPy 2.3 で測った値。

| 処理 | 時間 |
| --- | --- |
| 1 エポックの学習(12,665 件、1 件ずつ更新) | 0.30 秒 |
| 学習用とテスト用の正解率の計算(14,780 件の順伝播) | 0.05 秒 |
| 25 エポック(main.py 全体、読み込み・図を含む) | 約 9 秒 |
| `pytest`(ex4_answer の全テスト 159 件) | 約 5 秒 |

指示書の見込み(1 エポック 1 秒前後)より速い。実習室の PC では数倍かかる可能性があるので、学生向け README には「1 エポック 1 秒前後が目安」と書いた。

## 3. スモークテストの基準

`tests/test_smoke.py` は、既定のシード・学習率で **1 エポック** だけ学習し、テスト正解率が **0.90 以上** であることを確かめる。

根拠:

- **正しい実装**(ex1 ・ ex2 と同じ初期化): シード 0 で 0.9806。シード 0〜49 でも最小 0.9721。基準まで 7 ポイントの余裕がある。

- **壊れた実装**(シード 0、1 エポック): one-hot の順を逆 → 0.022、正解率で argmin → 0.019、勾配を $t - p$ → 0.463。
  2 個の ReLU がどちらも 0 しか出さなくなった場合は、出力がバイアスだけになり、多い方のクラス ‘1’ の割合 0.537 前後になる。 0.90
  は、これらと正しい実装のあいだに十分な間がある。

- **初期化が違う実装**: 学生の nn_core の初期化は配布のひな形(完成品)のままのはずだが、変えた場合も試した(シード 0〜19、1 エポック)。

| 初期化 | 最小 | 中央値 | 0.90 未満 |
| --- | --- | --- | --- |
| 重み N(0, 0.1²)、バイアス 0 | 0.9816 | 0.9825 | 0 / 20 |
| He の初期化(N(0, 2/n))、バイアス 0 | 0.9816 | 0.9820 | 0 / 20 |
| 重み・バイアスとも U(0, 1) | 0.9806 | 0.9820 | 0 / 20 |
| 重み・バイアスとも U(−1, 1) | 0.5371 | 0.9804 | 1 / 20 |
| 重み N(0, 3²)、バイアス U(0, 1) | 0.7390 | 0.9447 | 2 / 20 |

重みが大きい・負に偏る初期化では、2 個の ReLU が両方とも 0 しか出さなくなるシードがある。基準をこれより下げると壊れた実装と区別できないので、 0.90
のままにし、**学生向け README(6.2)に「実装が正しそうなのに下回ったら、既定のシードを変える」と書いた**。

25 エポックの結果はスモークテストでは確かめない(時間がかかるため)。

## 4. 確かめた結果(指示書 5 の完了の条件)

### 4.1 ex4_answer のテスト

```text
$ cd ex4_answer && pytest -q
159 passed in 4.78s
```

| テスト | 件数 | 結果 |
| --- | --- | --- |
| `tests/compat/`(ex2_answer のテスト、後方互換) | 75 | すべて合格 |
| `tests/test_nn_core_ext.py`(段階 1) | 31 | すべて合格 |
| `tests/test_mnist_data.py`(講師の部品) | 14 | すべて合格 |
| `tests/test_smoke.py`(スモークテスト) | 5 | すべて合格 |
| `tests/test_predict.py`(推論ツール、7 章) | 18 | すべて合格 |
| `tests/test_answer.py`(講師用: 配布の重みで 2,075 / 2,115、書き出し → 読み込みで不変、predict.py と key の照合など) | 16 | すべて合格 |

### 4.2 配布用の ex4 のテスト

`ex4/` の写しで、学生の進み具合ごとに `pytest` を実行した。

| 状態 | 結果 |
| --- | --- |
| 配布のまま(`src/nn_core/` が空) | テストを始めずに停止。`ERROR: src/nn_core/__init__.py がありません。ex2 で作った nn_core を src/nn_core/ にコピーしてください` |
| ex2_answer の nn_core を入れただけ(段階 1 なし) | `pytest -m stage1`: 29 失敗・ 2 合格(合格は後方互換の 2 件)。全体: 43 失敗・ 25 合格(predict のテストも段階 1 の恒等関数がないと失敗する) |
| ex4_answer の nn_core、`main.py` などはひな形のまま | 段階 1 は全合格、スモークテスト 5 件がすべて失敗 |
| すべて解答に置き換え | 68 件すべて合格 |
| すべて解答に置き換え、`mnist.npz` なし | 62 合格・ 6 スキップ(MNIST を読むテストだけスキップ) |
| すべて解答に置き換え、`tests/data/*.csv` なし | 63 合格・ 5 スキップ(テストベクタを読む predict のテストだけスキップ) |

### 4.3 既定値での学習と ex3 への受け渡し

- 既定値で学習し、テスト正解率 0.9825(2.1)。
- 書き出した npz で、ex3 の参照実装 `reference/ref_convert.py`(ex3_spec_pack.zip)と
  `ex3_answer/src/main.py` の両方が動き、 3 入力(`--pixels 23,24,31`)の表が一致した。違いは改行コードだけ(参照実装は
  CRLF、ex3_answer は仕様どおり LF)。

### 4.4 テストが誤りを検出するか

解答の写しに誤りを 1 つずつ入れ、配布するテスト(段階 1 ・データ・スモーク)と講師用のテスト(`test_answer.py`)を実行した。 指示書に挙がった 7
つ(表の上から * 印)はすべて、配布するテストで検出できた。

| 入れた誤り | 配布するテスト | 講師用のテスト | 最初に失敗したテスト |
| --- | --- | --- | --- |
| * softmax で最大値を引かない | 検出 | − | `test_softmax_does_not_overflow` |
| * 勾配を $t - p$ にする | 検出 | − | `test_softmax_cross_entropy_grad_is_p_minus_t` |
| * 交差エントロピーの log を忘れる | 検出 | − | `test_softmax_cross_entropy_values` |
| * 恒等関数の微分を 0 にする | 検出 | − | `test_identity_derivative_is_one` |
| * one-hot のクラスの順を逆にする | 検出 | 検出 | `test_test_accuracy_exceeds_threshold` |
| * 正解率で argmin を使う | 検出 | 検出 | `test_test_accuracy_exceeds_threshold` |
| * npz の重みを転置せずに書き出す | 検出 | 検出 | `test_weights_file_has_four_keys_and_shapes` |
| 交差エントロピーの − を忘れる | 検出 | − | `test_softmax_cross_entropy_values` |
| 交差エントロピーを `log(softmax(o))` で計算する | 検出 | − | `test_softmax_cross_entropy_with_large_outputs_is_finite` |
| softmax を総和でなく最大値で割る | 検出 | − | `test_softmax_sums_to_one_and_is_between_zero_and_one` |
| 恒等関数が ReLU になっている | 検出 | − | `test_identity_values` |
| MLP が引数 loss を無視する(常に二乗誤差) | 検出 | − | `test_mlp_rejects_unknown_loss` |
| MLP の loss の既定値が交差エントロピー | 検出 | − | `test_mlp_default_loss_is_squared_error` |
| npz の layer_1 だけ転置を忘れる | 検出 | 検出 | `test_reloaded_weights_give_same_accuracy` |
| npz を float64 で書き出す | 検出 | 検出 | `test_weights_file_has_four_keys_and_shapes` |
| main の隠れ層が sigmoid | 検出 | − | `test_reloaded_weights_give_same_accuracy` |
| main がデータのないときトレースバックを出す | 検出 | − | `test_missing_data_file_exits_with_error` |
| **読み込み(`load_weights`)で転置を忘れる** | 見逃し | 検出 | `test_distributed_weights_accuracy` |
| **main で損失を指定し忘れる(二乗誤差で学習)** | 見逃し | 見逃し | − |

`weights_io.py` は完成品として配布する(学生は書かない)ので、npz の書き出し・読み込みに関する誤り(表の * npz の転置、layer_1
の転置、float64、読み込みの転置)は、 学生が `weights_io.py`
を書き換えたときにだけ起きる。調べたのは、配布の部品を変えた場合にもテストが検出できるかの確認として。

検出できなかった 2 つについて:

- **読み込みの転置**: `main.py` は重みを読み込まないので、スモークテスト(コマンドラインの動作だけを見る)では確かめられない。 `load_weights`
  は完成品として配布し、講師用の `test_distributed_weights_accuracy` で 2,075 / 2,115 になることを確かめてある。
- **損失の指定忘れ**: 出力層 identity ・二乗誤差でも 1 エポックで 0.966 まで学習でき、スモークテストの基準を超える。1 エポック目の損失も
  0.112(交差エントロピー)と 0.086(二乗誤差)で近く、表示からは見分けにくい。コマンドラインの動作だけでは確かめられないので、テストは足していない。 提出された
  `main.py` で `loss="softmax_cross_entropy"` を指定しているかを目で確かめる。

### 4.5 Windows と画面のない環境

- パスはすべて `pathlib.Path` で扱い、テストは `sys.executable` で `main.py` を起動する(シェルや `/`
  区切りに依存しない)。表示は ASCII だけ。 Windows の実機では未確認。
- 図は `matplotlib.figure.Figure` と `FigureCanvasAgg` で描き、pyplot を使わない。`DISPLAY` を外し
  `MPLBACKEND=TkAgg` を指定しても PNG を保存できた。
- `save_weights` は開いたファイルを `np.savez` に渡すので、`--out` の拡張子が `.npz` でなくても指定どおりのファイル名になる。

## 5. 配布の方法(相談したいこと)

`mnist.npz` は約 11 MB で、git では管理しない(`.gitignore` で除外)。元のファイルは
`step_by_step/mnist/data/mnist.npz` (指示書の `mnist_7x7_bin_compressed.npz` と同じ中身。28×28
の元の画像)。配布の方法の候補:

1. **ex4.zip に同梱する**(推奨)。zip は 11 MB 程度になる。学生は何もしなくてよい。
2. LMS などに別に置き、学生が `ex4/` にダウンロードする。zip は小さいが、置き忘れると MNIST のテストがスキップになる(合格に見える)。
3. 課題 3 と同じフォルダ構成で共有フォルダに置き、`--data` で指定させる。

テストは `ex4/mnist.npz` だけを探す。ファイル名を変える場合は、`tests/conftest.py` の `MNIST_PATH` と `main.py` の
`--data` の既定値もそろえて変える。

**Pico 用のテストベクタ** も git では管理しない(`.gitignore` で除外)。配布の前に、`mlp_test_vectors.zip` の
`pico/*.csv`(4 つ)を `ex4/tests/data/` と `ex4_answer/tests/data/` に、`key/*.csv` を
`ex4_answer/tests/data/key/` にだけ置く。 **key は ex4/ に置かない**(`pred_3px_retrained` など、ex5
で学生が調べる答えが入っている)。 ex4/ のテストは、配布の重みでの判定を `tests/test_predict.py` の中に定数で持っているので、key
がなくても動く。

## 6. 指示書からの変更点

| 指示書 | この解答 | 理由 |
| --- | --- | --- |
| `--lr` | `--learning-rate` | ex2 の `main.py` に合わせた(指示書でも「ex2 の流儀に合わせて変えてよい」) |
| データのファイル名 `mnist_7x7_bin_compressed.npz` | `mnist.npz` | 中身は 28×28 の元の画像で、名前と合わないため(講師との相談で決定) |
| 発展課題の前置き「今の形でもすでに SGD(ミニバッチの大きさ 1)」 | 「逐次更新(オンライン学習)。毎エポックランダムに選ぶ・入れ替えると SGD」 | 配布版 ex2 の README の用語に合わせた(講師との相談で決定) |
| ex1 ・ ex2 のテストで後方互換を確かめる | ex2 のテストだけ | 1.2 のとおり、ex1 のテストは ex2 の nn_core でも通らない |
| main が学習曲線の図を描く(`--plot` の既定値 `learning_curve.png`) | `--plot` は任意。指定したときだけ図を保存し、スモークテストでは確かめない | 講師の指示 |
| 配布の重みは課題のディレクトリに置く | `tests/data/model_weights.npz` | `main.py` の `--out` の既定値 `model_weights.npz` で上書きされないように |
| (追加の指示書)predict.py の `id` は空行も数える CSV の行番号 | 空行は飛ばし、ベクタだけを 1 から数える | Pico の primary(`load_vectors`)は空行を飛ばし、REPL に `[n/N]` を出す。これと同じにした(講師との相談で決定)。配布の CSV には空行がないので、結果は同じ |
| (追加の指示書)テストに使う CSV と key を同梱する | CSV と key は git に入れず、配布の前に置く。期待する判定はテストのコードに書く | テストベクタは git に含めない方針のため(講師との相談で決定)。key には ex5 の答えが入っているため |
| (追加の指示書)重みの読み込みは学生の部品 | `weights_io.py` は完成品 | 先に講師の指示で完成品にしたため。predict.py は `load_weights` を使う |

指示書にない追加: 交差エントロピーが大きな出力で nan にならないことのテスト(1.1)、`--data`
のファイルがないときにトレースバックを出さずに終わることのスモークテスト(ex3 に合わせた)、 `test_answer.py` の one-hot
・正解率・重みの変換の小さな例。

## 7. 推論ツール predict.py

追加の指示書(`ex4_addendum_predict.md`)で加えた講師の部品。ex4/ と ex4_answer/ に同じものを置き、ex5 も引き継ぐ。 与えた重みを
[49, 2, 2](ReLU / identity)の MLP に読み込み(`weights_io.load_weights`)、Pico 用のテストベクタの各行について
`id, bits, o0, o1, y, y_volt_ideal, pred` を表示する(`--out` で CSV)。`--pixels`
を指定すると、ほかの画素の入力層の重みを 0 にしてから推論する。表示は小数 4 桁、CSV は小数 6 桁。

### 7.1 確かめた結果

| 確かめたこと | 結果 |
| --- | --- |
| 配布の重み・`--pixels 23,24,31`・`cp1_3in_8patterns.csv` | 判定 1, 1, 1, 1, 1, 1, 1, 0(ID 8 = 100 だけ '0')。key の `pred_3px_distributed` と一致 |
| 配布の重み・`--pixels 16,19,23,24,31,32`・`cp2_7x7_0.csv`・`cp2_7x7_1.csv` | key の `pred_6px_distributed` と一致 |
| 配布の重み・`--pixels` なし・`cp2_7x7_*` | key の `pred_49px` と一致 |
| 配布の重み・`--pixels 23,24,31`・`cp2_7x7_*`(`test_answer.py` だけ) | key の `pred_3px_distributed` と一致、`bits` が key の `x2x3x4` と一致 |
| 空行(空白だけの行、CRLF を含む)のある CSV | 空行を飛ばし、id は 1, 2, 3 |
| 49 列でない行、0 / 1 以外の値 | 行番号(空行も数えたファイルの行番号)つきの英語のメッセージで終了コード 2 |
| 不正な `--pixels`、存在しない重み・ CSV | トレースバックを出さずに終了コード 2 |
| `--pixels` で使わない画素の値を変える | 出力が変わらない(`--pixels` なしでは変わる) |
| o0 = o1 になる重み | `pred` = 0、`y` = 0 |

`ex4/tests/test_predict.py` の期待値は、key
の配布の重みの列(`pred_3px_distributed`・`pred_6px_distributed`・`pred_49px`)を
定数にしたもの。`ex4_answer/tests/test_answer.py` の `test_predict_matches_key_files` は、key があれば
key のファイルと直接照合する。

predict.py に誤りを 1 つずつ入れて確かめた: 空行も数える・判定を `>=` にする・`--pixels` で重みを 0 にしない・`bits` の順を逆にする・
y を o0 − o1 にする・ id を 0 から数える・判定を逆にする・ 0 / 1 以外の値を通す。どれも `test_predict.py` が検出した (`>=` は
o0 = o1 の重みのテストを足して検出できるようにした)。

学生向け README(5.2)には、使い方・列の意味・ CP2 での使い方(Pico の `[n/N]` と `id` が対応)・`y_volt_ideal`
は参考値で実機は LTspice と比べることを書いた。**どのパターンの判定が変わるかなどの答えは書いていない**。
