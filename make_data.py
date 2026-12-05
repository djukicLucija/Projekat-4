"""Korak 4a: generiše veliki skup podataka podijeljen u .npy fajlove (particije).

Pokretanje:  python make_data.py --total 80000000 --parts 16
(80 miliona tačaka x 8 B = ~640 MB na disku; smanji --total ako nemaš prostora)
"""
import argparse
from pathlib import Path

import numpy as np

from src.pipeline import make_signal

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=80_000_000)
    ap.add_argument("--parts", type=int, default=16)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    for old in out.glob("part_*.npy"):
        old.unlink()
    size = a.total // a.parts
    for i in range(a.parts):
        x = make_signal(size, seed=1000 + i, offset=i * size)
        np.save(out / f"part_{i:03d}.npy", x)
        print(f"part_{i:03d}.npy  ({size:,} tačaka)")
    print(f"Ukupno: {size * a.parts:,} tačaka u {a.parts} fajlova")
