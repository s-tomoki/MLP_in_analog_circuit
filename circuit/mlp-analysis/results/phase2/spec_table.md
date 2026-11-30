# Phase 2 スペック表:UniversalOpAmp2 パラメータと出典

## 1. データシート(取得元と版)

保存先:`circuit/mlp-analysis/datasheets/`(SHA-256 は `SOURCES.sha256`)

| IC | ファイル | 版 | 取得元 |
|---|---|---|---|
| NJU7032D | `NJU7031_NJU7032_NJU7034_E.pdf`(4 ページ) | 20250312 | https://www.nisshinbo-microdevices.co.jp/en/pdf/datasheet/NJU7031_NJU7032_NJU7034_E.pdf |
| NJU7062D | `NJU7061_NJU7062_NJU7064_E.pdf`(3 ページ) | Ver.1.1(2025/3/26) | https://www.nisshinbo-microdevices.co.jp/en/pdf/datasheet/NJU7061_NJU7062_NJU7064_E.pdf |
| NJU7062D の特性例 | `supplementary/NJU7021_NJU7022_NJU7024_E.pdf`(5 ページ) | Ver.20260724 | https://www.nisshinbo-microdevices.co.jp/en/pdf/datasheet/NJU7021_NJU7022_NJU7024_E.pdf(※1) |
| 参考 | `supplementary/NJU7061_NJU7062_NJU7064_J.pdf`、`supplementary/NJU7031_NJU7032_NJU7034_J.pdf` | — | 同サイトの /ja/pdf/datasheet/ |
| MCP6002 | `MCP6001-1R-1U-2-4_DS20001733L.pdf`(50 ページ) | DS20001733L | https://ww1.microchip.com/downloads/en/DeviceDoc/MCP6001-1R-1U-2-4-1-MHz-Low-Power-Op-Amp-DS20001733L.pdf |

※1 NJU7062 のデータシートには特性例のグラフがない。日本語版の 2 ページに「特性例は NJU7021/22/24 のデーターシートをご参照ください」とある。NJU7021/22/24 の電気的特性表は、Vos の最大値(10 mV)以外は NJU7061/62/64 と同じ値。

## 2. UniversalOpAmp2 の確認結果

- ライブラリ:`C:\Users\sugiu\AppData\Local\LTspice\lib\sub\UniversalOpAmp2.lib`(ASCII、24 行)
- シンボル:`lib\sym\OpAmps\UniversalOpAmp2.asy`(`SpiceModel level2`、`ModelFile UniversalOpAmp2.lib`)
- サブ回路は `.subckt level2 1 2 3 4 5` で、ピンは In+ In− V+ V− OUT(シンボルの SpiceOrder 1〜5 と一致)。

| パラメータ | lib の既定値 | 使われ方(lib 内) | 有効か |
|---|---|---|---|
| Avol | 1Meg | `G={Avol/Rout}` → **リニア値(V/V)** | ○ |
| GBW | 10Meg | `Cout={Avol/GBW/2/pi/Rout}` | ○(.op では影響しない) |
| Slew | 10Meg | `Iout={slew*Cout}` | ○(.op では影響しない) |
| ilimit | 25m | 出力スイッチの `ilimit={Ilimit}`(吐き出し・吸い込みとも) | ○ |
| rail | 0 | 出力スイッチの `Vser={Rail}` = 各電源からの電圧降下 | ○ |
| Vos | 0 | OTA の `ref={Vos}` | ○ |
| Rin | 1G(シンボルの既定は 500Meg) | 各入力から V+ と V− へ `2*Rin` | ○ |
| en, enk, in, ink, incm, incmk | 0 | ノイズ | ○(.op では影響しない) |
| Ib、Ios | — | **定義なし**(過去の fan-in 実験では渡していたが、無視されていた) | × |
| 静止電流 | — | **モデル化されていない** | × |

- **Vos の符号**(実測):Vos = +10 mV のとき、フォロワの出力は Vin + 10.000 mV、−10 mV のとき Vin − 10.000 mV。+Vos は「In+ に +Vos の電源を直列に入れる」のと同じ(`work/p2_checks/vos_sign.cir`)。
- 呼び出し方:`.include UniversalOpAmp2.lib` と、`level2 … params:` をラップするサブ回路(過去の fan-in 実験と同じ)。

## 3. 1N4007

- 出典:LTspice 付属ライブラリ `C:\Users\sugiu\AppData\Local\LTspice\lib\cmp\standard.dio`(ISO-8859)
- `.model 1N4007 D(Is=90p Rs=40m Cjo=30p N=1.4 TT=5u Iave=1 Vpk=1000 mfg=Diodes_Inc. type=silicon)`
- ネットリストには、この行をそのまま `.model` として記述する(ライブラリには依存させない)。

## 4. IC ごとのパラメータ表

UniversalOpAmp2 の列が、シミュレーションに渡す値。データシートの条件は、どの IC も回路の条件(+5/−1 V = 6 V、コンパレータは 3.3 V)とは違う。

| 項目 | NJU7032D | NJU7062D | MCP6002 | 出典と条件 |
|---|---|---|---|---|
| 電源電圧範囲 | 3〜16 V | 3〜16 V | 1.8〜6.0 V(特性保証は 5.5 V まで) | NJU7032:p.1 Features。NJU7062:p.1 Features。MCP:p.3 DC 表(Supply Voltage、Note 2) |
| 入力同相範囲 | VSS 〜 VDD−1 V(0〜9 V @ VDD=10 V、min) | 同左 | VSS−0.3 〜 VDD+0.3 V | NJU:p.2 表 VICM。MCP:p.3 VCMR |
| 入力の絶対最大定格 | VSS−0.3 V 〜 **VDD**(note1:VDD<18 V のときは VDD を超えないこと) | 同左 | **VSS−1.0 〜 VDD+1.0 V**(入力電流 ±2 mA 以内) | NJU:p.2 VIC と note1。MCP:p.3 Absolute Maximum Ratings |
| Vos(max)→ **Vos** | 10 mV | 2 mV | ±4.5 mV(VCM=VSS) | NJU:p.2 表(RS=50 Ω)。MCP:p.3 |
| Avol(typ / min)→ **Avol** | 95 / 80 dB → **5.62e4** | 95 / 80 dB → **5.62e4** | 112 / 88 dB → **3.98e5** | NJU:p.2 AV。MCP:p.3 AOL(VOUT=0.3 V〜VDD−0.3 V)。typ を採用 |
| GBW → **GBW** | 1.5 MHz | 0.4 MHz | 1.0 MHz | NJU:p.2 Ft(AV=40 dB、CL=10 pF)。MCP:p.4 GBWP |
| SR → **Slew** | 3.5 V/µs | 0.40 V/µs | 0.6 V/µs | NJU:p.2 SR。MCP:p.4 |
| 出力スイング → **rail** | VOM 9.80 V min(VDD=10 V、RL=1 MΩ)→ **0.2 V** | 同左 → **0.2 V** | VDD−25 mV / VSS+25 mV(VDD=5.5 V、RL=10 kΩ)→ **0.025 V** | NJU:p.2 VOM。MCP:p.3 VOL/VOH |
| 出力電流 → **ilimit** | 約 1 mA(特性グラフ、VDD=6 V、VIN=0.1 V)→ **1 mA** | 約 80〜100 µA(NJU7021 の特性グラフ、VDD=6 V)→ **0.1 mA** | ±23 mA(ISC、VDD=5.5 V)→ **23 mA** | NJU7032:p.3 “Output Current vs. Operating Voltage” と “Output Voltage vs. Output Current”。NJU7062:NJU7021 の p.4 の同じグラフ。MCP:p.3 ISC |
| 消費電流/ch(typ / max) | **1 / 2 mA** | 150 / 300 µA | 100 / 170 µA(IO=0、VDD=5.5 V) | NJU:p.2 IDD(/Circuit)。MCP:p.3 IQ |
| 入力インピーダンス → **Rin** | 1 TΩ | 1 TΩ | 10^13 Ω(ZCM) | NJU:p.2 RIN。MCP:p.3 ZCM |
| Ib | 1 pA typ | 1 pA typ | ±1 pA typ | level2 では表現できない(pA 級なので影響は無視できる) |
| 備考 | NJU7032D は NRND | NJU7062D は NRND | — | 各データシートの p.1 |

### V1(理想に近い設定)
- 指示書の指定どおり:Avol = 1e7、GBW = 100 MHz、ilimit = 1 A、rail = 0、Vos = 0。
- 指定のない値は lib の既定値:Slew = 10 MV/s、Rin = 1 GΩ。
- ダイオードは 1N4007。

### rail の採用理由(NJU の2品種)
- VOM は RL = 1 MΩ(ほぼ無負荷)で規定されている。min 値の 9.80 V @ VDD = 10 V から、降下量を 0.2 V とした。typ の 9.98 V なら 0.02 V。
- VOL は規定がないので、同じ 0.2 V とした。
- 負荷が重いときの出力電圧の低下は、ilimit(特性グラフの出力電流)で表現する。回路の負荷は 1〜数 kΩ で、データシートの条件とは大きく違う。

## 5. UniversalOpAmp2 で表現できない項目(Phase 2 では後処理で検出する)

| 項目 | 扱い |
|---|---|
| 入力同相範囲の制限(NJU:VDD−1 V より上) | 全オペアンプの in+ 電圧を範囲と照合し、段ごとに違反件数を数える |
| 位相反転 | NJU7032 の p.3 “Offset Voltage vs. Input Voltage” では、入力が VDD 付近になるとオフセットが急増する。モデル化されていないので、上の違反件数と併せて「実機確認が必要」と報告する |
| 入力の絶対最大定格 | コンパレータの入力を照合する。NJU は VDD(3.3 V)、MCP は VDD+1.0 V(4.3 V) |
| 静止電流 | 13 ch(add-sum、ideal-diode、follower が各 4、コンパレータが 1)× Iq を、電源電流に加算する(typ と max の両方) |
| Ib / Ios | pA 級なので無視する |
| 出力電流の非対称性、負荷による出力スイングの変化 | ilimit は対称のスイッチでモデル化される。電流制限の近くでの挙動は近似にすぎない |
