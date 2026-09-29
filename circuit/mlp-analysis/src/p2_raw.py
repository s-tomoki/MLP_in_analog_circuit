"""Minimal reader for LTspice binary .raw files of stepped .op runs (Flags: real stepped).

Layout: UTF-16LE header up to "Binary:\\n", then per point the first variable (step param)
as float64 and the others as float32 (or all float64 if the header flags say "double").
"""

import re

import numpy as np


def read_raw(path):
    b = open(path, "rb").read()
    marker = "Binary:\n".encode("utf-16-le")
    i = b.find(marker)
    if i < 0:
        raise ValueError(f"{path}: not a binary raw file")
    header = b[:i].decode("utf-16-le")
    names = re.findall(r"^\t\d+\t(\S+)\t", header, re.M)
    npts = int(re.search(r"No\. Points:\s*(\d+)", header).group(1))
    flags = re.search(r"Flags:\s*(.*)", header).group(1)
    if "complex" in flags:
        raise ValueError("complex data not supported")
    other = "<f8" if "double" in flags else "<f4"
    dt = np.dtype([("v0", "<f8")] + [(f"v{k}", other) for k in range(1, len(names))])
    data = np.frombuffer(b[i + len(marker):], dtype=dt, count=npts)
    return {name: data[f"v{k}"].astype(np.float64) for k, name in enumerate(names)}
