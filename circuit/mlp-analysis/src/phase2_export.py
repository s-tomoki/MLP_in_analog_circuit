"""Step 7: hand-over to Phase 2 (patterns_phase2.csv, phase2_notes.md)."""

import csv
import json

import numpy as np

import dataset
import paths

OUT = paths.project("output_dir")
E24 = [1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
       3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1]
E12 = E24[::2]
E6 = E24[::4]


def e_series(v):
    m = round(v / 10 ** np.floor(np.log10(v)), 3)
    for name, s in (("E6", E6), ("E12", E12), ("E24", E24)):
        if m in s:
            return name
    return "非 E 系列"


def ohm(v):
    for unit, k in (("M", 1e6), ("k", 1e3)):
        if v >= k:
            return f"{v / k:g}{unit}"
    return f"{v:g}"


def write_patterns():
    p = np.load(OUT / "patterns.npz")
    r = np.load(OUT / "case_results.npz")
    pats, cnt, lab, spl = p["patterns"], p["counts"], p["label_counts"], p["split_counts"]
    m4 = r["4__margin"]
    order = np.lexsort((-cnt, np.abs(m4)))
    with open(OUT / "patterns_phase2.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["pattern_id", "on_pixels", "pattern24", "count", "n_label0", "n_label1",
                     "n_train", "n_test", "pred_0s", "pred_0r", "softmax_p1_minus_p0",
                     "pred_4", "margin_4_V", "abs_margin_4_V"])
        for i in order:
            on = " ".join(str(k) for k, b in zip(dataset.ACTIVE_PIXELS, pats[i]) if b)
            wr.writerow([i, on, "".join(str(int(b)) for b in pats[i]), cnt[i], lab[i, 0],
                         lab[i, 1], spl[i, 0], spl[i, 1], int(r["0s__pred"][i]),
                         int(r["0r__pred"][i]), f"{r['0s__margin'][i]:.6f}", int(r["4__pred"][i]),
                         f"{m4[i]:.6f}", f"{abs(m4[i]):.6f}"])
    return len(order)


def resistor_table(net):
    rows = []
    for n in net["neurons"]:
        for side in ("neg", "pos"):
            for c in n[side]:
                for ref, v in zip(c["refs"], c["part_values"]):
                    rows.append((ref, n["name"], n["addsum"], side.upper(), c["net"], v))
        rows.append((f"Rf({n['addsum']})", n["name"], n["addsum"], "帰還", "OUT–NEG", n["rf"]))
    return sorted(rows, key=lambda r: (r[1], r[3], r[4]))


def write_notes():
    cfg = json.loads((paths.PROJECT_ROOT / "config" / "cases.json").read_text())
    net = json.loads((OUT / "netlist_rnd.json").read_text())
    st = json.loads((OUT / "run_state.json").read_text())
    s = "# Phase 2 への引き継ぎメモ\n\n"
    s += ("Phase 1 では、元の .asc、.asy、PWL ファイルを変更していない。以下の修正は Python 側の"
          "回路表現(`config/cases.json` の `fixes` と `circuits`)にだけ反映している。"
          "Phase 2 で LTspice を回すときは、作業コピーの .asc に同じ修正を入れること。\n\n")

    s += "## 1. 回路図の修正\n\n"
    rows = []
    for key, fx in cfg["fixes"].items():
        used = [c for c, d in cfg["circuits"].items() if key in d.get("fixes", [])]
        if fx["value"] == 0:
            new = "0 Ω(短絡・削除)"
        elif "split" in fx:
            new = " + ".join(ohm(v) for v in fx["split"]) + f"(直列 {ohm(fx['value'])})"
        else:
            new = ohm(fx["value"])
        rows.append((fx["ref"], new, ", ".join(used), fx["reason"]))
    s += "| 部品 | 修正後 | 適用する回路 | 理由 |\n|---|---|---|---|\n"
    s += "".join(f"| {a} | {b} | {c} | {d} |\n" for a, b, c, d in rows)
    s += ("\n- R116:削除して N032 と P011 を直結する。これで N032 → R133(6.8k)→ VCC になる。\n"
          "- R75 と R81:回路図は、理論値版の転記ミス(R16 = 6.9k、R22 = 57.1k。"
          "CSV の値はそれぞれ 69.3k と 571k で、1/10 になっている)を引き継いでいた。\n"
          "- 参考:丸め版の L0_P0 のバイアス抵抗 R83 は 10k で、CSV の 8.27k から +21% ずれている。"
          "§3 で確定している値なので変更していない。\n")

    s += "\n## 2. 抵抗表(丸め版・修正後)と 10 倍スケール版\n\n"
    s += ("Rf、GND 1k、VCC バイアス抵抗を含む全抵抗が対象。"
          "直列の抵抗は部品ごとに分けて示す(例:R66 + R119)。\n\n")
    tab = resistor_table(net)
    s += "| 部品 | ニューロン | add-sum | 側 | 接続先 | 値 | 系列 | ×10 | ×10 の系列 |\n"
    s += "|---|---|---|---|---|---|---|---|---|\n"
    bad, big = [], []
    for ref, nname, xs, side, to, v in tab:
        e1, e10 = e_series(v), e_series(v * 10)
        if e1 != e10 or e10 == "非 E 系列":
            bad.append(ref)
        if v * 10 > 1e6:
            big.append(f"{ref}({ohm(v * 10)})")
        s += f"| {ref} | {nname} | {xs} | {side} | {to} | {ohm(v)} | {e1} | {ohm(v * 10)} | {e10} |\n"
    s += (f"\n- 部品数:{len(tab)} 本(Rf を含む)。10 倍しても系列が変わらないことを確認した"
          f"(不一致:{', '.join(bad) or 'なし'})。10 倍しても仮数は変わらないので、"
          "E 系列の値は E 系列のまま残る。\n")
    s += ("- Rf は add-sum サブ回路の `.param R=1k` で共通に定義されている。"
          "10 倍版では `.param R=10k` にする。\n")
    s += (f"- 10 倍すると 1 MΩ を超える部品:{', '.join(big) or 'なし'}。"
          "実オペアンプの入力バイアス電流による誤差に注意すること。\n")
    s += ("- ideal-diode サブ回路の負荷抵抗 R1(10k、OUT–GND)は重みに関与しないので、"
          "上の表には含めていない。\n")

    s += "\n## 3. V13 の件\n\n"
    s += ("- 元の .asc では V13(ネット IN_13)が `pwl_pixel_1.txt` を参照している。"
          "本来は `pwl_pixel_13.txt` のはず。Phase 1 では変更していない。\n"
          "- Phase 1 では IN_k を画素 k から直接生成した。"
          "参考値として、IN_13 を画素 1 から与えた場合の 0s との一致率は次のとおり。\n\n")
    s += "| ケース | 0s との一致率(IN_13 = 画素 k) | IN_13 = 画素 1 |\n|---|---|---|\n"
    for cid, j in st["judge"].items():
        s += f"| {cid} | {j['agree']:.2%} | {j['v13']:.2%} |\n"
    s += ("\n- データ全体で画素 1 は常に 0 なので、IN_13 = 画素 1 は IN_13 = 0 V と同じ。"
          "Phase 2 で PWL 入力を使う場合は、V13 を `pwl_pixel_13.txt` に直すか、"
          "差があることを前提に照合すること。\n")

    s += "\n## 4. Phase 2 での注意\n\n"
    s += ("- `patterns_phase2.csv` は、ケース4のマージン |V(L1_P1) − V(L1_P0)| が小さい順に並べてある。"
          "過渡解析では、先頭から必要な件数を PWL 化すれば、判定の厳しいパターンを優先して確認できる。"
          "`on_pixels` は 1 になっている画素の番号 k。\n"
          "- タイ(両出力 0 V)のパターンでは、実コンパレータの出力は、オフセットやヒステリシスで決まる。\n"
          "- 理想モデルでは、スーパーダイオードのオペアンプ出力を V_out と同じとして扱った。"
          "実際には V_out + V_D(ダイオードの順方向電圧)まで振れるので、"
          "上側レールの余裕はその分だけ小さくなる。"
          "負入力のときは、D1 が出力を約 −V_D にクランプするので、+5/−1 V 電源でも収まる。\n"
          "- 正の重みの減衰:POS 側の GND 1k があるため、正の重みとバイアスが"
          "ニューロンごとに 0.30〜0.64 倍に縮んでいる(summary.md の診断ケース D2)。"
          "Phase 2 の評価基準は、現状の回路(ケース4)を基準とするか、"
          "再設計後の回路を基準とするかを決めておく必要がある。\n")
    (OUT / "phase2_notes.md").write_text(s, encoding="utf-8")


def main():
    n = write_patterns()
    write_notes()
    print(f"patterns_phase2.csv: {n} rows; phase2_notes.md written")


if __name__ == "__main__":
    main()
