"""Korak 4b: skaliranje pomoću Dask-a na veći skup podataka.

Poređenje:
  - NumPy baseline: sve particije se učitaju u memoriju i obrade odjednom (1 jezgro)
  - Dask: svaka particija je zaseban zadatak (dask.delayed), izvršava se paralelno
    sa 1, 2, 4, ... radnika; podaci se nikad ne učitavaju u memoriju odjednom.

Pokretanje:  python make_data.py   (prvo)
             python dask_scaling.py
Rezultat:    results/dask_scaling.csv, results/dask_scaling.png, Markdown tabela
"""
import csv
import os
import time
from pathlib import Path

import dask
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import detect_np, process_partition

W, THR = 100, 4.0
REPEAT = 3


def numpy_baseline(files):
    x = np.concatenate([np.load(f) for f in files])
    _, c = detect_np(x, W, THR)
    return c


def dask_run(files, workers):
    nxt = files[1:] + [None]
    tasks = [dask.delayed(process_partition)(f, n, W, THR) for f, n in zip(files, nxt)]
    res = dask.compute(*tasks, scheduler="processes", num_workers=workers)
    return sum(r[0] for r in res)


def best(fn, *args):
    times, out = [], None
    for _ in range(REPEAT):
        t0 = time.perf_counter()
        out = fn(*args)
        times.append(time.perf_counter() - t0)
    return min(times), out


if __name__ == "__main__":
    files = sorted(str(p) for p in Path("data").glob("part_*.npy"))
    if not files:
        raise SystemExit("Nema podataka - prvo pokreni: python make_data.py")
    n_total = sum(np.load(f, mmap_mode="r").shape[0] for f in files)
    Path("results").mkdir(exist_ok=True)

    cpu = os.cpu_count() or 2
    worker_list = sorted({1, 2, 4, cpu} & set(range(1, cpu + 1)))

    t_np, c_np = best(numpy_baseline, files)
    rows = [("NumPy (sve u memoriji, 1 jezgro)", t_np, 1.0, True)]
    for k in worker_list:
        t, c = best(dask_run, files, k)
        rows.append((f"Dask, {k} radnik(a)", t, t_np / t, c == c_np))

    with open("results/dask_scaling.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["verzija", "vrijeme_s", "ubrzanje_vs_numpy", "isti_broj_anomalija"])
        for r in rows:
            wr.writerow([r[0], f"{r[1]:.3f}", f"{r[2]:.2f}", r[3]])

    print(f"\nn={n_total:,} tačaka u {len(files)} particija, anomalija={c_np}\n")
    print("| Verzija | Vrijeme (s) | Ubrzanje vs NumPy | Isti rezultat |")
    print("|---|---:|---:|:---:|")
    for name, t, sp, same in rows:
        print(f"| {name} | {t:.2f} | {sp:.2f}× | {'✓' if same else '✗'} |")

    ks = worker_list
    sp = [r[2] for r in rows[1:]]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(ks, sp, color="#257de0", lw=2, marker="o", ms=8,
            markeredgecolor="white", markeredgewidth=2, label="Dask")
    ax.plot(ks, ks, color="#666666", lw=1, ls="--", label="idealno (linearno)")
    for k, s in zip(ks, sp):
        ax.annotate(f"{s:.2f}×", (k, s), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=9, color="#191919")
    ax.set_xticks(ks)
    ax.set_xlabel("Broj Dask radnika (procesa)")
    ax.set_ylabel("Ubrzanje vs NumPy")
    ax.set_title(f"Dask skaliranje, n={n_total:,}", loc="left", fontsize=11)
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    fig.tight_layout()
    fig.savefig("results/dask_scaling.png", dpi=150)
    print("\nSačuvano: results/dask_scaling.csv, results/dask_scaling.png")
