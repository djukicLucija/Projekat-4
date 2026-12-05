"""Korak 2: profilisanje spore verzije (timeit + cProfile).

Pokretanje:  python profile_baseline.py
Rezultat:    results/profile.txt
Alternativa (py-spy):  py-spy record -o results/flame.svg -- python profile_baseline.py
"""
import cProfile
import io
import pstats
import timeit
from pathlib import Path

from src.pipeline import detect_py, make_signal

N, W, THR = 50_000, 100, 4.0

if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    x = make_signal(N, seed=42)

    # timeit: 3 ponavljanja, uzima se najbolje vrijeme
    t = min(timeit.repeat(lambda: detect_py(x, W, THR), number=1, repeat=3))
    print(f"timeit (najbolje od 3): {t:.3f} s za n={N:,}, w={W}")

    pr = cProfile.Profile()
    pr.enable()
    detect_py(x, W, THR)
    pr.disable()

    buf = io.StringIO()
    pstats.Stats(pr, stream=buf).sort_stats("cumulative").print_stats(12)
    report = f"timeit (najbolje od 3): {t:.3f} s, n={N}, w={W}\n\n" + buf.getvalue()
    Path("results/profile.txt").write_text(report, encoding="utf-8")
    print(report)
