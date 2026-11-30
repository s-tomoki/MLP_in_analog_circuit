# NJU7043 の UniversalOpAmp2 パラメータ(N43u)と、MCP6002 との比較

## データシート
- NJU7043:`datasheets/NJU7043_E.pdf`(7 ページ、版 20250310)。取得元は https://www.nisshinbo-microdevices.co.jp/en/pdf/datasheet/NJU7043_E.pdf 。SHA-256 は `datasheets/SOURCES_phase5.sha256`。
  - 電気的特性は **VDD = 3.0 V でしか規定されていない**(p.3)。回路の電源(合計 5.5 V)での値は、特性グラフ(p.4〜6)から推定する。
- MCP6002:`datasheets/MCP6001-1R-1U-2-4_DS20001733L.pdf`(Phase 2 の `results/phase2/spec_table.md` と同じ)。

## N43u(UniversalOpAmp2 level2)のパラメータ
| パラメータ | 値 | 出典と条件 |
|---|---|---|
| Avol | **31623**(90 dB typ。min は 70 dB = 3162) | p.3 AV、RL = 10 kΩ、VDD = 3 V。Phase 2 と同じく typ を採用 |
| GBW | 0.8 MHz | p.3 GB、RL = 10 kΩ |
| Slew | 0.7 V/µs | p.3 SR |
| rail | **0.05 V** | p.3 VOH1 ≥ 2.95 V / VOL1 ≤ 0.05 V(RL = 10 kΩ、VDD = 3 V)。RL = 600 Ω では 0.10 V |
| ilimit | **40 mA** | p.1 Features「High Output Current 40 mA typ.(Vo = 0 V)」 |
| Vos(±max) | **10 mV** | p.3 VIO max |
| Rin | 1 TΩ | p.1 Features「High Input Impedance 1T typ.」 |
| Iq(後加算用) | 300 µA/ch(typ)、500 µA/ch(max) | p.3 IDD = 600 / 1,000 µA(2 回路、VDD = 3 V)。p.4 のグラフでは、5 V で約 650 µA(2 回路) |

## MCP6002 と NJU7043 の比較(実装条件:V+ = +5 V、V− = −0.5 V、合計 5.5 V)
| 項目 | MCP6002 | NJU7043 | 回路での評価 |
|---|---|---|---|
| 電源電圧(推奨/動作) | 1.8〜6.0 V(特性保証は 5.5 V まで) | **1.8〜5.5 V**(p.2) | どちらも 5.5 V は保証範囲の上限ちょうど。Analog Discovery 3 の誤差で上振れすると、NJU7043 は推奨範囲を外れる。MCP6002 は動作範囲(6.0 V)内に収まる |
| 電源電圧(絶対最大) | 7.0 V | 7 V | 余裕は 1.5 V |
| 入力同相範囲 | VSS − 0.3 〜 VDD + 0.3 V | VSS 〜 VDD(p.1。p.3 では VDD = 3 V で 0〜3 V) | スーパーダイオードの in+ は、飽和時に V− + rail まで下がる(MCP6002 で −0.475 V、NJU7043 で約 −0.45 V)。どちらも範囲内 |
| 入力端子の絶対最大定格 | VSS − 1.0 〜 VDD + 1.0 V(±2 mA 以内) | **VSS 〜 VDD**(p.2 note 4:電源電圧が 7 V 未満なら、入力は電源電圧を超えないこと。**VSS より下の余裕なし**) | NJU7043 は、どの入力も −0.5 V を下回ってはいけない。Step 4 の `stress_check.csv` で確認する |
| 差動入力電圧 VID | \|VDD − VSS\|(実質、制限なし) | **±7 V** | どちらも問題なし(NJM2732 の ±1 V とは違う) |
| 出力電流 | ±23 mA(ISC、5.5 V) | 40 mA typ(Vo = 0 V) | 回路の負荷は最大約 0.4 mA(×10 版) |
| 出力・電源端子の電流(絶対最大) | ±30 mA | 規定なし(PD で制限:DIP8 は 500 mW) | Phase 4 の D1 削除版では、最悪の 2 ch の和が 0.84 mA(MCP6002) |
| Iq/ch | 100 µA typ / 170 µA max | 300 µA typ / 500 µA max | NJU7043 は約 3 倍 |
| VIO max | 4.5 mV | 10 mV | NJU7043 は約 2 倍 |
| Avol(typ) | 112 dB | 90 dB | |
| 備考 | — | 電気的特性は VDD = 3 V でのみ規定 | |
