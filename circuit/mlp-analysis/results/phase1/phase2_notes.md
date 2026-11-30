# Phase 2 への引き継ぎメモ

Phase 1 では、元の .asc、.asy、PWL ファイルを変更していない。以下の修正は Python 側の回路表現(`config/cases.json` の `fixes` と `circuits`)にだけ反映している。Phase 2 で LTspice を回すときは、作業コピーの .asc に同じ修正を入れること。

## 1. 回路図の修正

| 部品 | 修正後 | 適用する回路 | 理由 |
|---|---|---|---|
| R116 | 0 Ω(短絡・削除) | rnd, rnd_asdrawn | R116 (7.4k) was copied from the exact-value circuit by mistake; short it so that N032 -> R133 (6.8k) -> VCC. |
| R75 | 68k | rnd | IN_40 -> X17 NEG: drawn 6.9k is a x1/10 transcription error of 69.3k (CSV); E-series 68k. |
| R81 | 560k | rnd | IN_38 -> X17 POS: drawn 47k derives from the x1/10 transcription error (57.1k vs CSV 571k); E-series 560k. |
| R100 | 4.7k + 3.3k(直列 8k) | rnd | 8.7k (IN_31 -> X18 POS) was left unrounded; replaced by series 4.7k + 3.3k = 8.0k. |
| R16 | 69.3k | exact | Exact circuit, IN_40 -> X1 NEG: drawn 6.9k, CSV 69.3k (x1/10 transcription error). |
| R22 | 571k | exact | Exact circuit, IN_38 -> X1 POS: drawn 57.1k, CSV 571k (x1/10 transcription error). |

- R116:削除して N032 と P011 を直結する。これで N032 → R133(6.8k)→ VCC になる。
- R75 と R81:回路図は、理論値版の転記ミス(R16 = 6.9k、R22 = 57.1k。CSV の値はそれぞれ 69.3k と 571k で、1/10 になっている)を引き継いでいた。
- 参考:丸め版の L0_P0 のバイアス抵抗 R83 は 10k で、CSV の 8.27k から +21% ずれている。§3 で確定している値なので変更していない。

## 2. 抵抗表(丸め版・修正後)と 10 倍スケール版

Rf、GND 1k、VCC バイアス抵抗を含む全抵抗が対象。直列の抵抗は部品ごとに分けて示す(例:R66 + R119)。

| 部品 | ニューロン | add-sum | 側 | 接続先 | 値 | 系列 | ×10 | ×10 の系列 |
|---|---|---|---|---|---|---|---|---|
| R60 | L0_P0_RND | X17 | NEG | IN_10 | 10k | E6 | 100k | E6 |
| R61 | L0_P0_RND | X17 | NEG | IN_11 | 10k | E6 | 100k | E6 |
| R62 | L0_P0_RND | X17 | NEG | IN_12 | 10k | E6 | 100k | E6 |
| R63 | L0_P0_RND | X17 | NEG | IN_16 | 20k | E24 | 200k | E24 |
| R64 | L0_P0_RND | X17 | NEG | IN_17 | 6.8k | E6 | 68k | E6 |
| R65 | L0_P0_RND | X17 | NEG | IN_20 | 6.8k | E6 | 68k | E6 |
| R66 | L0_P0_RND | X17 | NEG | IN_23 | 2.2k | E6 | 22k | E6 |
| R119 | L0_P0_RND | X17 | NEG | IN_23 | 6.8k | E6 | 68k | E6 |
| R67 | L0_P0_RND | X17 | NEG | IN_24 | 2.2k | E6 | 22k | E6 |
| R120 | L0_P0_RND | X17 | NEG | IN_24 | 2.2k | E6 | 22k | E6 |
| R68 | L0_P0_RND | X17 | NEG | IN_26 | 3.3k | E6 | 33k | E6 |
| R121 | L0_P0_RND | X17 | NEG | IN_26 | 3.3k | E6 | 33k | E6 |
| R69 | L0_P0_RND | X17 | NEG | IN_27 | 6.8k | E6 | 68k | E6 |
| R70 | L0_P0_RND | X17 | NEG | IN_30 | 6.8k | E6 | 68k | E6 |
| R71 | L0_P0_RND | X17 | NEG | IN_31 | 10k | E6 | 100k | E6 |
| R72 | L0_P0_RND | X17 | NEG | IN_33 | 6.8k | E6 | 68k | E6 |
| R73 | L0_P0_RND | X17 | NEG | IN_34 | 1k | E6 | 10k | E6 |
| R122 | L0_P0_RND | X17 | NEG | IN_34 | 10k | E6 | 100k | E6 |
| R74 | L0_P0_RND | X17 | NEG | IN_37 | 33k | E6 | 330k | E6 |
| R75 | L0_P0_RND | X17 | NEG | IN_40 | 68k | E6 | 680k | E6 |
| R109 | L0_P0_RND | X17 | POS | 0 | 1k | E6 | 10k | E6 |
| R76 | L0_P0_RND | X17 | POS | IN_13 | 33k | E6 | 330k | E6 |
| R123 | L0_P0_RND | X17 | POS | IN_13 | 47k | E6 | 470k | E6 |
| R77 | L0_P0_RND | X17 | POS | IN_18 | 22k | E6 | 220k | E6 |
| R124 | L0_P0_RND | X17 | POS | IN_18 | 33k | E6 | 330k | E6 |
| R78 | L0_P0_RND | X17 | POS | IN_19 | 15k | E6 | 150k | E6 |
| R125 | L0_P0_RND | X17 | POS | IN_19 | 47k | E6 | 470k | E6 |
| R79 | L0_P0_RND | X17 | POS | IN_25 | 4.7k | E6 | 47k | E6 |
| R80 | L0_P0_RND | X17 | POS | IN_32 | 6.8k | E6 | 68k | E6 |
| R81 | L0_P0_RND | X17 | POS | IN_38 | 560k | E12 | 5.6M | E12 |
| R82 | L0_P0_RND | X17 | POS | IN_39 | 47k | E6 | 470k | E6 |
| R83 | L0_P0_RND | X17 | POS | VCC | 10k | E6 | 100k | E6 |
| Rf(X17) | L0_P0_RND | X17 | 帰還 | OUT–NEG | 1k | E6 | 10k | E6 |
| R84 | L0_P1_RND | X18 | NEG | IN_13 | 68k | E6 | 680k | E6 |
| R85 | L0_P1_RND | X18 | NEG | IN_25 | 1.5k | E6 | 15k | E6 |
| R126 | L0_P1_RND | X18 | NEG | IN_25 | 1.5k | E6 | 15k | E6 |
| R86 | L0_P1_RND | X18 | NEG | IN_32 | 4.7k | E6 | 47k | E6 |
| R110 | L0_P1_RND | X18 | POS | 0 | 1k | E6 | 10k | E6 |
| R87 | L0_P1_RND | X18 | POS | IN_10 | 15k | E6 | 150k | E6 |
| R88 | L0_P1_RND | X18 | POS | IN_11 | 6.8k | E6 | 68k | E6 |
| R89 | L0_P1_RND | X18 | POS | IN_12 | 6.8k | E6 | 68k | E6 |
| R90 | L0_P1_RND | X18 | POS | IN_16 | 33k | E6 | 330k | E6 |
| R91 | L0_P1_RND | X18 | POS | IN_17 | 2.2k | E6 | 22k | E6 |
| R127 | L0_P1_RND | X18 | POS | IN_17 | 3.3k | E6 | 33k | E6 |
| R92 | L0_P1_RND | X18 | POS | IN_18 | 15k | E6 | 150k | E6 |
| R93 | L0_P1_RND | X18 | POS | IN_19 | 10k | E6 | 100k | E6 |
| R128 | L0_P1_RND | X18 | POS | IN_19 | 10k | E6 | 100k | E6 |
| R94 | L0_P1_RND | X18 | POS | IN_20 | 6.8k | E6 | 68k | E6 |
| R95 | L0_P1_RND | X18 | POS | IN_23 | 10k | E6 | 100k | E6 |
| R96 | L0_P1_RND | X18 | POS | IN_24 | 4.7k | E6 | 47k | E6 |
| R97 | L0_P1_RND | X18 | POS | IN_26 | 10k | E6 | 100k | E6 |
| R98 | L0_P1_RND | X18 | POS | IN_27 | 6.8k | E6 | 68k | E6 |
| R99 | L0_P1_RND | X18 | POS | IN_30 | 6.8k | E6 | 68k | E6 |
| R100a | L0_P1_RND | X18 | POS | IN_31 | 4.7k | E6 | 47k | E6 |
| R100b | L0_P1_RND | X18 | POS | IN_31 | 3.3k | E6 | 33k | E6 |
| R101 | L0_P1_RND | X18 | POS | IN_33 | 6.8k | E6 | 68k | E6 |
| R102 | L0_P1_RND | X18 | POS | IN_34 | 10k | E6 | 100k | E6 |
| R103 | L0_P1_RND | X18 | POS | IN_37 | 15k | E6 | 150k | E6 |
| R129 | L0_P1_RND | X18 | POS | IN_37 | 15k | E6 | 150k | E6 |
| R104 | L0_P1_RND | X18 | POS | IN_38 | 3.3k | E6 | 33k | E6 |
| R130 | L0_P1_RND | X18 | POS | IN_38 | 4.7k | E6 | 47k | E6 |
| R105 | L0_P1_RND | X18 | POS | IN_39 | 10k | E6 | 100k | E6 |
| R106 | L0_P1_RND | X18 | POS | IN_40 | 2.2k | E6 | 22k | E6 |
| R131 | L0_P1_RND | X18 | POS | IN_40 | 15k | E6 | 150k | E6 |
| R107 | L0_P1_RND | X18 | POS | IN_41 | 47k | E6 | 470k | E6 |
| R132 | L0_P1_RND | X18 | POS | IN_41 | 220k | E6 | 2.2M | E6 |
| R108 | L0_P1_RND | X18 | POS | VCC | 6.8k | E6 | 68k | E6 |
| Rf(X18) | L0_P1_RND | X18 | 帰還 | OUT–NEG | 1k | E6 | 10k | E6 |
| R111 | L1_P0_RND | X23 | NEG | L0_P0_RND | 680 | E6 | 6.8k | E6 |
| R112 | L1_P0_RND | X23 | NEG | VCC | 4.7k | E6 | 47k | E6 |
| R117 | L1_P0_RND | X23 | POS | 0 | 1k | E6 | 10k | E6 |
| R113 | L1_P0_RND | X23 | POS | L0_P1_RND | 1k | E6 | 10k | E6 |
| Rf(X23) | L1_P0_RND | X23 | 帰還 | OUT–NEG | 1k | E6 | 10k | E6 |
| R114 | L1_P1_RND | X24 | NEG | L0_P1_RND | 1.5k | E6 | 15k | E6 |
| R118 | L1_P1_RND | X24 | POS | 0 | 1k | E6 | 10k | E6 |
| R115 | L1_P1_RND | X24 | POS | L0_P0_RND | 680 | E6 | 6.8k | E6 |
| R133 | L1_P1_RND | X24 | POS | VCC | 6.8k | E6 | 68k | E6 |
| Rf(X24) | L1_P1_RND | X24 | 帰還 | OUT–NEG | 1k | E6 | 10k | E6 |

- 部品数:78 本(Rf を含む)。10 倍しても系列が変わらないことを確認した(不一致:なし)。10 倍しても仮数は変わらないので、E 系列の値は E 系列のまま残る。
- Rf は add-sum サブ回路の `.param R=1k` で共通に定義されている。10 倍版では `.param R=10k` にする。
- 10 倍すると 1 MΩ を超える部品:R81(5.6M), R132(2.2M)。実オペアンプの入力バイアス電流による誤差に注意すること。
- ideal-diode サブ回路の負荷抵抗 R1(10k、OUT–GND)は重みに関与しないので、上の表には含めていない。

## 3. V13 の件

- 元の .asc では V13(ネット IN_13)が `pwl_pixel_1.txt` を参照している。本来は `pwl_pixel_13.txt` のはず。Phase 1 では変更していない。
- Phase 1 では IN_k を画素 k から直接生成した。参考値として、IN_13 を画素 1 から与えた場合の 0s との一致率は次のとおり。

| ケース | 0s との一致率(IN_13 = 画素 k) | IN_13 = 画素 1 |
|---|---|---|
| D1 | 100.00% | 99.99% |
| D2 | 97.23% | 97.24% |
| 1inf | 97.26% | 97.27% |
| D3 | 97.33% | 97.36% |
| 1 | 97.26% | 97.27% |
| 2 | 97.26% | 97.27% |
| 3 | 97.33% | 97.33% |
| 4 | 97.33% | 97.33% |

- データ全体で画素 1 は常に 0 なので、IN_13 = 画素 1 は IN_13 = 0 V と同じ。Phase 2 で PWL 入力を使う場合は、V13 を `pwl_pixel_13.txt` に直すか、差があることを前提に照合すること。

## 4. Phase 2 での注意

- `patterns_phase2.csv` は、ケース4のマージン |V(L1_P1) − V(L1_P0)| が小さい順に並べてある。過渡解析では、先頭から必要な件数を PWL 化すれば、判定の厳しいパターンを優先して確認できる。`on_pixels` は 1 になっている画素の番号 k。
- タイ(両出力 0 V)のパターンでは、実コンパレータの出力は、オフセットやヒステリシスで決まる。
- 理想モデルでは、スーパーダイオードのオペアンプ出力を V_out と同じとして扱った。実際には V_out + V_D(ダイオードの順方向電圧)まで振れるので、上側レールの余裕はその分だけ小さくなる。負入力のときは、D1 が出力を約 −V_D にクランプするので、+5/−1 V 電源でも収まる。
- 正の重みの減衰:POS 側の GND 1k があるため、正の重みとバイアスがニューロンごとに 0.30〜0.64 倍に縮んでいる(summary.md の診断ケース D2)。Phase 2 の評価基準は、現状の回路(ケース4)を基準とするか、再設計後の回路を基準とするかを決めておく必要がある。
