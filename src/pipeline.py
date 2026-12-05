"""
Detekcija anomalija u senzorskim podacima pomoću pokretnog (rolling) z-score-a.

Za svaki prozor x[j : j+w] računa se srednja vrijednost i standardna devijacija,
pa z-score posljednjeg elementa u prozoru:

    z_j = (x[j+w-1] - mean_j) / std_j

Tačka je anomalija ako je |z_j| > prag.

Ovaj fajl sadrži više implementacija ISTE funkcije:
  - detect_py         : spora, čisti Python (polazna verzija, O(n*w))
  - detect_np         : NumPy, kumulativne sume (O(n), vektorizovano)
  - detect_numba      : Numba JIT, jedan prolaz sa kliznim sumama (opciono)
  - detect_mp         : multiprocessing, podjela niza na dijelove + NumPy
  - process_partition : obrada jednog dijela podataka sa diska (koristi Dask)
"""
from __future__ import annotations

import math
import os
from multiprocessing import Pool

import numpy as np


# ---------------------------------------------------------------------------
# 1) Spora verzija - čisti Python
# ---------------------------------------------------------------------------
def mean_py(vals):
    s = 0.0
    for v in vals:
        s += v
    return s / len(vals)


def std_py(vals, m):
    s = 0.0
    for v in vals:
        s += (v - m) ** 2
    return math.sqrt(s / len(vals))


def rolling_zscore_py(x, w):
    n = len(x)
    out = []
    for j in range(n - w + 1):
        win = x[j:j + w]          # kopija liste u svakoj iteraciji
        m = mean_py(win)          # w koraka
        s = std_py(win, m)        # još w koraka
        out.append((x[j + w - 1] - m) / s if s > 0 else 0.0)
    return out


def count_anomalies_py(z, thr):
    return sum(1 for v in z if abs(v) > thr)


def detect_py(x, w, thr):
    """Polazna (spora) verzija. Vraća (z niz, broj anomalija)."""
    xs = [float(v) for v in x]
    z = rolling_zscore_py(xs, w)
    return np.array(z), count_anomalies_py(z, thr)


# ---------------------------------------------------------------------------
# 2) NumPy - kumulativne sume, O(n) umjesto O(n*w)
# ---------------------------------------------------------------------------
def rolling_zscore_np(x, w):
    x = np.asarray(x, dtype=np.float64)
    # z-score ne zavisi od pomjeraja; oduzimanje x[0] smanjuje grešku zaokruživanja
    x = x - x[0]
    c1 = np.empty(x.size + 1)
    c1[0] = 0.0
    np.cumsum(x, out=c1[1:])
    c2 = np.empty(x.size + 1)
    c2[0] = 0.0
    np.cumsum(x * x, out=c2[1:])

    s1 = c1[w:] - c1[:-w]                  # suma svakog prozora
    s2 = c2[w:] - c2[:-w]                  # suma kvadrata svakog prozora
    m = s1 / w
    var = np.maximum(s2 / w - m * m, 0.0)
    s = np.sqrt(var)
    last = x[w - 1:]
    z = np.zeros_like(m)
    np.divide(last - m, s, out=z, where=s > 0)
    return z


def detect_np(x, w, thr):
    z = rolling_zscore_np(x, w)
    return z, int(np.count_nonzero(np.abs(z) > thr))


# ---------------------------------------------------------------------------
# 3) Numba (opciono - koristi se samo ako je numba instalirana)
# ---------------------------------------------------------------------------
try:
    from numba import njit

    @njit(cache=True)
    def _rolling_zscore_numba(x, w):
        n = x.size
        out = np.zeros(n - w + 1)
        base = x[0]
        s1 = 0.0
        s2 = 0.0
        for i in range(w):
            v = x[i] - base
            s1 += v
            s2 += v * v
        for j in range(n - w + 1):
            if j > 0:
                old = x[j - 1] - base
                new = x[j + w - 1] - base
                s1 += new - old
                s2 += new * new - old * old
            m = s1 / w
            var = s2 / w - m * m
            if var < 0.0:
                var = 0.0
            s = math.sqrt(var)
            if s > 0.0:
                out[j] = (x[j + w - 1] - base - m) / s
        return out

    def detect_numba(x, w, thr):
        z = _rolling_zscore_numba(np.asarray(x, dtype=np.float64), w)
        return z, int(np.count_nonzero(np.abs(z) > thr))

    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False
    detect_numba = None


# ---------------------------------------------------------------------------
# 4) Multiprocessing - podjela na dijelove sa preklapanjem od w-1 tačaka
# ---------------------------------------------------------------------------
def _chunk_job(args):
    seg, w, thr = args
    return detect_np(seg, w, thr)


def split_with_overlap(x, w, parts):
    """Dijeli x tako da svaki dio ima još w-1 tačaka sa sljedećeg dijela.
    Spojeni izlazi daju tačno isti z niz kao obrada cijelog niza."""
    n_out = len(x) - w + 1
    bounds = np.linspace(0, n_out, parts + 1, dtype=np.int64)
    return [x[a:b + w - 1] for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def detect_mp(x, w, thr, processes=None):
    processes = processes or os.cpu_count() or 2
    segs = split_with_overlap(np.asarray(x, dtype=np.float64), w, processes)
    with Pool(processes) as pool:
        res = pool.map(_chunk_job, [(s, w, thr) for s in segs])
    z = np.concatenate([r[0] for r in res])
    return z, sum(r[1] for r in res)


# ---------------------------------------------------------------------------
# 5) Obrada jedne particije sa diska (koriste je numpy baseline i Dask)
# ---------------------------------------------------------------------------
def process_partition(path, next_path, w, thr):
    """Učitava jedan dio (.npy) i prvih w-1 tačaka sljedećeg dijela
    (preko mmap, bez učitavanja cijelog fajla). Vraća (broj anomalija, broj z vrijednosti)."""
    x = np.load(path)
    if next_path is not None:
        head = np.load(next_path, mmap_mode="r")[: w - 1]
        x = np.concatenate([x, np.asarray(head)])
    z = rolling_zscore_np(x, w)
    return int(np.count_nonzero(np.abs(z) > thr)), int(z.size)


# ---------------------------------------------------------------------------
# Generisanje podataka
# ---------------------------------------------------------------------------
def make_signal(n, seed=0, offset=0):
    """Sintetički senzor: temperatura ~20°C + dnevni ciklus + šum + rijetki skokovi."""
    rng = np.random.default_rng(seed)
    t = np.arange(offset, offset + n, dtype=np.float64)
    x = 20.0 + 3.0 * np.sin(2 * np.pi * t / 1440.0) + rng.normal(0.0, 0.5, n)
    spikes = rng.random(n) < 0.001
    x[spikes] += rng.choice([-1.0, 1.0], spikes.sum()) * rng.uniform(4, 8, spikes.sum())
    return x
