"""Pico 用のテストベクタごとの判定を表示する推論ツール(用意した部品。変更しなくてよい)。

重みの npz を nn_core の [49, 2, 2] の MLP(隠れ層 ReLU、出力層 identity)に読み込み、
テストベクタの CSV(ヘッダなし、1 行 49 列の 0 / 1)の各行について、出力層の値と判定を表にする。
--pixels を指定すると、回路と同じ条件にするため、ほかの画素の入力層の重みを 0 にしてから推論する。

例:
    python src/predict.py --weights model_weights.npz --pixels 23,24,31 \
        --testvecs cp1_3in_8patterns.csv
    python src/predict.py --weights model_weights.npz --pixels 16,19,23,24,31,32 \
        --testvecs cp2_7x7_0.csv --out pred_6in_0.csv
"""

import argparse
import csv
import sys
from pathlib import Path

from mnist_data import NUM_PIXELS
from weights_io import load_weights

try:
    from nn_core import MLP
except ImportError as e:
    sys.exit(f"error: cannot import nn_core ({e}). Copy your nn_core from ex2 into src/nn_core/.")

LAYER_SIZES = [NUM_PIXELS, 2, 2]
OUT_SCALE = 0.25  # 回路の出力 y = (o1 - o0) × 0.25
VCC = 3.3  # 入力の 1 に当たる電圧(V)
COLUMNS = ["id", "bits", "o0", "o1", "y", "y_volt_ideal", "pred"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the [49, 2, 2] MLP on each test vector of a Pico CSV and print "
        "the outputs and the predicted class."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Weights file (.npz) with layer_0_weights etc., in the distributed format.",
    )
    parser.add_argument(
        "--pixels",
        default=None,
        help="Comma-separated pixel indices used by the circuit, e.g. '23,24,31' (0..48, "
        "row-major). Input weights of the other pixels are set to 0. Default: use the "
        "weights as they are.",
    )
    parser.add_argument(
        "--testvecs",
        type=Path,
        required=True,
        help="Test vector CSV for the Pico (no header, 49 values of 0/1 per line, row-major).",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="Also write the table to this CSV file (optional)."
    )
    return parser.parse_args(argv)


def parse_pixels(text):
    """--pixels の文字列を、画素の番号の昇順のリストにする(ex3 と同じ書き方)。

    引数:
        text (str | None): コンマ区切りの画素の番号(0〜48)。None なら None を返す。
    戻り値:
        list[int] | None: 画素の番号の昇順のリスト。
    例外:
        ValueError: 整数でない・範囲外・重複・空の項目があるとき(メッセージは英語)。
    """
    if text is None:
        return None
    pixels = []
    for item in text.split(","):
        item = item.strip()
        try:
            pixel = int(item)
        except ValueError:
            raise ValueError(f"--pixels: not an integer: {item!r}") from None
        if not 0 <= pixel < NUM_PIXELS:
            raise ValueError(f"--pixels: out of range (0..{NUM_PIXELS - 1}): {pixel}")
        if pixel in pixels:
            raise ValueError(f"--pixels: duplicated: {pixel}")
        pixels.append(pixel)
    return sorted(pixels)


def load_testvecs(path):
    """Pico 用のテストベクタの CSV を読む。

    空行(空白だけの行を含む)は飛ばし、ベクタだけを 1 から数える。
    Pico(primary)の REPL に出る [n/N] の n と同じ番号になる。

    引数:
        path (str | pathlib.Path): CSV のパス(ヘッダなし、1 行 49 列の 0 / 1、行優先)。
    戻り値:
        list[list[int]]: ベクタのリスト。i 番目(0 から)の id は i + 1。
    例外:
        OSError: ファイルが読めないとき。
        ValueError: 49 列でない・0 / 1 以外の値がある・ベクタが 1 つもないとき。
            メッセージは英語で、ファイル名と行番号(空行も数えた行番号)を含む。
    """
    path = Path(path)
    vectors = []
    with open(path, encoding="ascii", errors="replace") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            values = [v.strip() for v in line.split(",")]
            if len(values) != NUM_PIXELS:
                raise ValueError(
                    f"{path}:{line_no}: expected {NUM_PIXELS} values, got {len(values)}"
                )
            bad = [v for v in values if v not in ("0", "1")]
            if bad:
                raise ValueError(f"{path}:{line_no}: values must be 0 or 1, got {bad[0]!r}")
            vectors.append([int(v) for v in values])
    if not vectors:
        raise ValueError(f"{path}: no test vectors")
    return vectors


def build_mlp(weights_path, pixels=None):
    """重みを [49, 2, 2] の MLP に読み込む。pixels を与えたら、ほかの画素の入力層の重みを 0 にする。

    引数:
        weights_path (str | pathlib.Path): 重みの npz のパス。
        pixels (list[int] | None): 回路で使う画素の番号。None なら重みをそのまま使う。
    戻り値:
        nn_core.MLP: 隠れ層 ReLU、出力層 identity の MLP。
    例外:
        OSError: ファイルが読めないとき。
        ValueError: 重みの形が [49, 2, 2] でないとき。
    """
    params = load_weights(weights_path)
    shapes = [W.shape for W, _ in params]
    expected = [(n_out, n_in) for n_in, n_out in zip(LAYER_SIZES[:-1], LAYER_SIZES[1:])]
    if shapes != expected:
        got = [(n_in, n_out) for n_out, n_in in shapes]
        raise ValueError(f"{weights_path}: weights must be [49, 2, 2], got layer shapes {got}")
    if pixels is not None:
        W0, b0 = params[0]
        mask = [1.0 if i in pixels else 0.0 for i in range(NUM_PIXELS)]
        params[0] = (W0 * mask, b0)
    mlp = MLP(LAYER_SIZES, seed=0, activation="relu", output_activation="identity")
    mlp.set_weights(params)
    return mlp


def predict_rows(mlp, vectors, pixels=None):
    """各ベクタについて、表の 1 行(辞書)を作る。

    引数:
        mlp (nn_core.MLP): build_mlp で作った MLP。
        vectors (list[list[int]]): load_testvecs の戻り値。
        pixels (list[int] | None): 回路で使う画素の番号。bits の列に使う。
    戻り値:
        list[dict]: キーは COLUMNS。
            id: 1 から数えたベクタの番号、bits: pixels の画素の値を番号の昇順に並べた文字列
            (pixels が None なら "")、o0・o1: 出力層の値(softmax の前)、
            y: (o1 - o0) × 0.25、y_volt_ideal: 3.3 × y、pred: o1 > o0 なら 1、そうでなければ 0。
    """
    rows = []
    for i, vec in enumerate(vectors, 1):
        o0, o1 = (float(v) for v in mlp.forward(vec))
        y = (o1 - o0) * OUT_SCALE
        rows.append(
            {
                "id": i,
                "bits": "" if pixels is None else "".join(str(vec[p]) for p in pixels),
                "o0": o0,
                "o1": o1,
                "y": y,
                "y_volt_ideal": VCC * y,
                "pred": 1 if o1 > o0 else 0,
            }
        )
    return rows


def format_row(row, digits):
    """表の 1 行を、列の順の文字列のリストにする(小数は digits 桁、電圧は digits - 1 桁)。"""
    return [
        str(row["id"]),
        row["bits"],
        f"{row['o0']:.{digits}f}",
        f"{row['o1']:.{digits}f}",
        f"{row['y']:.{digits}f}",
        f"{row['y_volt_ideal']:.{digits - 1}f}",
        str(row["pred"]),
    ]


def print_table(rows):
    """表と、件数・判定ごとの件数を標準出力に表示する。"""
    lines = [COLUMNS] + [format_row(row, 4) for row in rows]
    widths = [max(len(line[k]) for line in lines) for k in range(len(COLUMNS))]
    for line in lines:
        print("  ".join(text.rjust(width) for text, width in zip(line, widths)))
    n1 = sum(row["pred"] for row in rows)
    print(f"Total: {len(rows)} vectors  pred 0: {len(rows) - n1}  pred 1: {n1}")


def write_csv(rows, path):
    """表を CSV(ASCII、改行は \\n、小数 6 桁)に書き出す。"""
    with open(path, "w", newline="", encoding="ascii") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow(format_row(row, 6))


def main(argv=None):
    """コマンドラインの引数で推論し、表を表示する(--out のときは CSV にも書き出す)。

    戻り値:
        int: 終了コード。成功なら 0、引数・重み・CSV に誤りがあるときや書けないときは 2。
    """
    args = parse_args(argv)
    try:
        pixels = parse_pixels(args.pixels)
        vectors = load_testvecs(args.testvecs)
        mlp = build_mlp(args.weights, pixels)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    rows = predict_rows(mlp, vectors, pixels)
    pixel_text = "all 49" if pixels is None else ",".join(map(str, pixels))
    print(f"weights={args.weights}  pixels={pixel_text}  testvecs={args.testvecs}")
    print_table(rows)
    if args.out is not None:
        try:
            write_csv(rows, args.out)
        except OSError as e:
            print(f"error: cannot write {args.out}: {e}", file=sys.stderr)
            return 2
        print(f"Saved: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
