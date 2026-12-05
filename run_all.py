"""Pokreće cijeli projekat i sam upisuje rezultate u README.md.

Pokretanje:  python run_all.py
             python run_all.py --total 40000000   (manji Dask skup, ako je disk/RAM mali)
"""
import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

README = Path("README.md")


def run(*args):
    print(f"\n=== python {' '.join(args)} ===", flush=True)
    subprocess.run([sys.executable, *args], check=True)


def fmt(v, dec):
    return f"{float(v):,.{dec}f}".replace(",", " ").replace(".", ",")


def replace_block(text, name, new):
    pat = re.compile(rf"(<!-- {name}_START -->\n).*?(\n<!-- {name}_END -->)", re.S)
    return pat.sub(lambda m: m.group(1) + new.strip() + m.group(2), text)


def bench_table():
    rows = list(csv.DictReader(open("results/speedup.csv", encoding="utf-8")))
    out = ["| Verzija | Vrijeme (s) | Ubrzanje | Isti rezultat |", "|---|---:|---:|:---:|"]
    for r in rows:
        ok = "✓" if r["isti_rezultat"] == "True" else "✗"
        out.append(f"| {r['verzija']} | {fmt(r['vrijeme_s'], 4)} | {fmt(r['ubrzanje'], 1)}× | {ok} |")
    best = max(rows[1:], key=lambda r: float(r["ubrzanje"]))
    return "\n".join(out), best


def profile_table():
    txt = Path("results/profile.txt").read_text(encoding="utf-8")
    out = ["| Funkcija | Broj poziva | tottime (s) | cumtime (s) |", "|---|---:|---:|---:|"]
    shares = {}
    for name in ("rolling_zscore_py", "std_py", "mean_py", "count_anomalies_py"):
        m = re.search(rf"^\s*(\d+)\s+([\d.]+)\s+[\d.]+\s+([\d.]+)\s+[\d.]+\s+\S+\({name}\)", txt, re.M)
        if m:
            calls = f"{int(m.group(1)):,}".replace(",", " ")
            out.append(f"| `{name}` | {calls} | {fmt(m.group(2), 3)} | {fmt(m.group(3), 3)} |")
            shares[name] = float(m.group(3))
    total = shares.get("rolling_zscore_py", 1.0)
    pct = 100 * (shares.get("std_py", 0) + shares.get("mean_py", 0)) / total
    return "\n".join(out), pct


def dask_table():
    rows = list(csv.DictReader(open("results/dask_scaling.csv", encoding="utf-8")))
    out = ["| Verzija | Vrijeme (s) | Ubrzanje vs NumPy | Isti rezultat |", "|---|---:|---:|:---:|"]
    for r in rows:
        ok = "✓" if r["isti_broj_anomalija"] == "True" else "✗"
        out.append(f"| {r['verzija']} | {fmt(r['vrijeme_s'], 2)} | {fmt(r['ubrzanje_vs_numpy'], 2)}× | {ok} |")
    dask_rows = rows[1:]
    best = max(dask_rows, key=lambda r: float(r["ubrzanje_vs_numpy"]))
    one = dask_rows[0]
    k = re.search(r"(\d+)", best["verzija"]).group(1)
    sp = float(best["ubrzanje_vs_numpy"])
    comment = (
        f"Najbolji rezultat Dask daje sa {k} radnika: {fmt(sp, 2)}× u odnosu na NumPy verziju "
        f"({fmt(best['vrijeme_s'], 2)} s naspram {fmt(rows[0]['vrijeme_s'], 2)} s). "
        + (f"Već sa jednim radnikom Dask je brži od NumPy-ja ({fmt(one['ubrzanje_vs_numpy'], 2)}×), "
           f"jer obrađuje manje dijelove koji bolje staju u keš procesora. "
           if float(one["ubrzanje_vs_numpy"]) >= 1 else
           f"Sa jednim radnikom Dask je nešto sporiji od NumPy-ja ({fmt(one['ubrzanje_vs_numpy'], 2)}×), "
           f"jer plaća pokretanje procesa i raspoređivanje zadataka. ")
        + f"Ubrzanje ne raste linearno sa brojem radnika "
        f"jer dio vremena odlazi na čitanje sa diska i režijske troškove procesa. "
        f"Najveća prednost Dask-a je što nikad ne drži cijeli skup u memoriji, pa isti kod radi i za "
        f"podatke veće od RAM-a, dok NumPy verzija tada pada."
    )
    return "\n".join(out), comment


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=80_000_000)
    a = ap.parse_args()

    run("profile_baseline.py")
    run("benchmark.py")
    run("make_data.py", "--total", str(a.total), "--parts", "16")
    run("dask_scaling.py")

    text = README.read_text(encoding="utf-8")
    pt, pct = profile_table()
    text = replace_block(text, "PROFILE", pt)
    text = replace_block(text, "PROFILE_PCT", f"≈ {pct:.0f} %")
    bt, best = bench_table()
    text = replace_block(text, "BENCH", bt)
    text = replace_block(text, "BENCH_BEST", f"{fmt(best['ubrzanje'], 0)}× ({best['verzija']})")
    dt, comment = dask_table()
    text = replace_block(text, "DASK", dt)
    text = replace_block(text, "DASK_COMMENT", comment)
    README.write_text(text, encoding="utf-8")
    print("\nGotovo! README.md je ažuriran tvojim rezultatima.")
