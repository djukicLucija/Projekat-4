"""Korak 3: ubrzanje (NumPy, Numba, multiprocessing) uz provjeru istog rezultata.

Pokretanje:  python benchmark.py
Rezultat:    results/speedup.csv, results/speedup.png, tabela u konzoli (Markdown)
"""
import csv
import os
import timeit
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import (HAS_NUMBA, detect_mp, detect_np, detect_numba,
                          detect_py, make_signal)

N, W, THR = 200_000, 100, 4.0
REPEAT = 5


def best_time(fn, repeat):
    return min(timeit.repeat(fn, number=1, repeat=repeat))


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    x = make_signal(N, seed=42)

    z_ref, c_ref = detect_py(x, W, THR)
    t_py = best_time(lambda: detect_py(x, W, THR), 2)

    variants = [("NumPy", detect_np)]
    if HAS_NUMBA:
        detect_numba(x[:1000], W, THR)          # zagrijavanje (JIT kompilacija)
        variants.append(("Numba", detect_numba))
    variants.append((f"Multiprocessing ({os.cpu_count()} proc.)", detect_mp))

    rows = [("Čisti Python (polazno)", t_py, 1.0, True)]
    for name, fn in variants:
        z, c = fn(x, W, THR)
        same = bool(np.allclose(z, z_ref, rtol=1e-6, atol=1e-6) and c == c_ref)
        t = best_time(lambda: fn(x, W, THR), REPEAT)
        rows.append((name, t, t_py / t, same))

    with open("results/speedup.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["verzija", "vrijeme_s", "ubrzanje", "isti_rezultat"])
        for r in rows:
            wr.writerow([r[0], f"{r[1]:.5f}", f"{r[2]:.1f}", r[3]])

    print(f"\nn={N:,}, w={W}, prag={THR}, anomalija={c_ref}\n")
    print("| Verzija | Vrijeme (s) | Ubrzanje | Isti rezultat |")
    print("|---|---:|---:|:---:|")
    for name, t, sp, same in rows:
        print(f"| {name} | {t:.4f} | {sp:,.1f}× | {'✓' if same else '✗'} |")

    # grafik: jedna serija -> jedna boja, logaritamska skala jer su razlike ogromne
    names = [r[0] for r in rows]
    speed = [r[2] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bars = ax.barh(names[::-1], speed[::-1], color="#257de0", height=0.55)
    ax.set_xscale("log")
    ax.axvline(5, color="#666666", lw=1, ls="--")
    ax.text(5, -0.65, " cilj 5×", color="#666666", fontsize=9, va="center")
    ax.set_ylim(-0.85, len(names) - 0.5)
    for b, s in zip(bars, speed[::-1]):
        ax.text(b.get_width() * 1.15, b.get_y() + b.get_height() / 2,
                f"{s:,.0f}×", va="center", fontsize=9, color="#191919")
    ax.set_xlabel("Ubrzanje u odnosu na čisti Python (log skala)", color="#191919")
    ax.set_title(f"Ubrzanje detekcije anomalija (n={N:,}, w={W})",
                 loc="left", fontsize=11, color="#191919")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0.5, max(speed) * 4)
    fig.tight_layout()
    fig.savefig("results/speedup.png", dpi=150)
    print("\nSačuvano: results/speedup.csv, results/speedup.png")
