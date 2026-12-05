# Mini projekat 4: optimizacija i skaliranje

**Predmet:** Napredno programiranje (FIST4NP), UDG
**Studentkinja:** Lucija Đukić

## 1. Odabrana spora funkcija

**Detekcija anomalija u senzorskim podacima pomoću pokretnog z-score-a.**

Za svaki prozor dužine `w` računa se srednja vrijednost i standardna devijacija, pa
z-score posljednje tačke u prozoru:

```
z_j = (x[j+w-1] - mean(x[j:j+w])) / std(x[j:j+w])
```

Tačka je anomalija ako je `|z_j| > 4`. Podaci su sintetički senzor temperature
(~20 °C, dnevni ciklus, Gausov šum i rijetki skokovi).

Polazna verzija (`detect_py` u `src/pipeline.py`) je napisana u čistom Pythonu: za
svaki od `n` prozora pravi kopiju liste i dvaput prolazi kroz `w` elemenata, pa je
složenost **O(n · w)**.

## 2. Profilisanje: gdje je usko grlo

```bash
python profile_baseline.py          # timeit + cProfile -> results/profile.txt
py-spy record -o results/flame.svg -- python profile_baseline.py   # opciono
```

Izvod iz `cProfile` (n = 50 000, w = 100):

<!-- PROFILE_START -->
| Funkcija | Broj poziva | tottime (s) | cumtime (s) |
|---|---:|---:|---:|
| `rolling_zscore_py` | 1 | 0,082 | 1,032 |
| `std_py` | 49 901 | 0,743 | 0,762 |
| `mean_py` | 49 901 | 0,171 | 0,179 |
| `count_anomalies_py` | 1 | 0,000 | 0,018 |
<!-- PROFILE_END -->

**Zaključak profilisanja:** praktično svo vrijeme (<!-- PROFILE_PCT_START -->
≈ 91 %
<!-- PROFILE_PCT_END -->) troše `std_py` i `mean_py`,
koje se pozivaju jednom po prozoru i svaka iznova sabira `w` vrijednosti. Ostatak
pipeline-a (brojanje anomalija, pravljenje niza) je zanemarljiv. Dakle, usko grlo je
**ponovno računanje sume za svaki prozor**, a ne I/O ili sama detekcija.

## 3. Ubrzanje

Ideja: suma prozora se ne mora računati iznova. Uz kumulativne sume
`C1 = cumsum(x)` i `C2 = cumsum(x²)` važi

```
sum(x[j:j+w])  = C1[j+w] - C1[j]
sum(x²[j:j+w]) = C2[j+w] - C2[j]
var = E[x²] - (E[x])²
```

pa se svi prozori računaju vektorski u **O(n)**. Implementirane verzije:

| Verzija | Funkcija | Tehnika |
|---|---|---|
| NumPy | `detect_np` | kumulativne sume, bez Python petlji |
| Numba | `detect_numba` | JIT petlja sa kliznim sumama (pokreće se ako je numba instalirana) |
| Multiprocessing | `detect_mp` | niz se dijeli na dijelove sa preklapanjem od `w-1` tačaka, svaki proces radi NumPy |

Da bi rezultat ostao isti, prije kumulativnih suma oduzima se `x[0]` (z-score ne zavisi
od pomjeraja, a manje vrijednosti znače manju grešku zaokruživanja). Ispravnost se
provjerava sa `np.allclose(z, z_ref, rtol=1e-6, atol=1e-6)` i poređenjem broja anomalija.

```bash
python benchmark.py                 # -> results/speedup.csv, results/speedup.png
```

**Rezultati** (n = 200 000, w = 100, 178 anomalija, svi rezultati provjereni):

<!-- BENCH_START -->
| Verzija | Vrijeme (s) | Ubrzanje | Isti rezultat |
|---|---:|---:|:---:|
| Čisti Python (polazno) | 3,7357 | 1,0× | ✓ |
| NumPy | 0,0101 | 370,3× | ✓ |
| Numba | 0,0022 | 1 687,5× | ✓ |
| Multiprocessing (8 proc.) | 2,8968 | 1,3× | ✓ |
<!-- BENCH_END -->

![Grafik ubrzanja](results/speedup.png)

Najveće ubrzanje: <!-- BENCH_BEST_START -->
1 688× (Numba)
<!-- BENCH_BEST_END -->, što je daleko iznad cilja od 5×. Najveći dobitak dolazi od **promjene
algoritma** (O(n·w) → O(n)) zajedno sa vektorizacijom. Multiprocessing je ovdje
sporiji od samog NumPy-ja jer su podaci mali: pokretanje procesa i kopiranje nizova
između njih košta više od samog računanja.

## 4. Skaliranje pomoću Dask-a

Podaci se generišu kao više `.npy` particija (podrazumijevano 80 miliona tačaka,
16 fajlova, ≈ 640 MB). Svaka particija je zaseban `dask.delayed` zadatak koji učitava
svoj fajl i samo prvih `w-1` tačaka sljedećeg (preko `mmap`), pa rezultat ostaje
identičan obradi cijelog niza. Dask nikad ne drži sve podatke u memoriji odjednom.

```bash
python make_data.py --total 80000000 --parts 16
python dask_scaling.py              # -> results/dask_scaling.csv, results/dask_scaling.png
```

**Rezultati:**

<!-- DASK_START -->
| Verzija | Vrijeme (s) | Ubrzanje vs NumPy | Isti rezultat |
|---|---:|---:|:---:|
| NumPy (sve u memoriji, 1 jezgro) | 4,43 | 1,00× | ✓ |
| Dask, 1 radnik(a) | 5,79 | 0,77× | ✓ |
| Dask, 2 radnik(a) | 4,60 | 0,96× | ✓ |
| Dask, 4 radnik(a) | 4,12 | 1,08× | ✓ |
| Dask, 8 radnik(a) | 4,57 | 0,97× | ✓ |
<!-- DASK_END -->

![Dask skaliranje](results/dask_scaling.png)

<!-- DASK_COMMENT_START -->
Najbolji rezultat Dask daje sa 4 radnika: 1,08× u odnosu na NumPy verziju (4,12 s naspram 4,43 s). Sa jednim radnikom Dask je nešto sporiji od NumPy-ja (0,77×), jer plaća pokretanje procesa i raspoređivanje zadataka. Ubrzanje ne raste linearno sa brojem radnika jer dio vremena odlazi na čitanje sa diska i režijske troškove procesa. Najveća prednost Dask-a je što nikad ne drži cijeli skup u memoriji, pa isti kod radi i za podatke veće od RAM-a, dok NumPy verzija tada pada.
<!-- DASK_COMMENT_END -->

## 5. Zaključak

- Profilisanje je pokazalo da je usko grlo ponovno sabiranje svakog prozora
  (`std_py` i `mean_py`), a ne ostatak pipeline-a.
- Promjena algoritma (kumulativne sume, O(n·w) → O(n)) dala je najveći dobitak:
  NumPy je oko 370× brži, a Numba oko 1700× brža od polazne verzije, uz isti rezultat.
- Multiprocessing je dao samo 1,3×: na Windows-u se svaki proces pokreće iznova i
  podaci se kopiraju, pa ti troškovi pojedu skoro sav dobitak.
- Dask na 80 miliona tačaka daje najviše 1,08× u odnosu na NumPy (sa 4 radnika), a
  1,4× u odnosu na Dask sa 1 radnikom. Posao je ograničen čitanjem sa diska (640 MB),
  a ne računanjem, pa više procesa malo pomaže; sa 8 radnika je čak sporije jer se
  procesi takmiče za disk. Glavna prednost Dask-a ovdje je što nikad ne drži cijeli
  skup u memoriji, pa isti kod radi i za podatke veće od RAM-a.
- Pouka: prvo profilisati i popraviti algoritam; paralelizacija pomaže tek kada je
  posao ograničen procesorom, a ne diskom ili pokretanjem procesa.
  
## 6. Rad sa AI alatom

**Alat:** Claude (Anthropic), u jednom razgovoru.

**Upotrijebljeni upiti (redom):**

1. „treba mi pomoc" – uz sliku zadatka Mini projekta 4.
2. Na pitanje AI-ja izabrala sam: *„Ti izaberi primjer"* i *„Kompletan projekat"*.
3. „ajde daj mi korak po korak sta se desavalo" – tražila sam objašnjenje svakog koraka
   (spora funkcija, profilisanje, kumulativne sume, preklapanje dijelova, Dask).
4. „sta da radim" – uputstvo za pokretanje i predaju.
5. „ajde ti to odradi" – AI je dodao skriptu `run_all.py` koja pokreće sva mjerenja
   i sama upisuje rezultate u ovaj README.

**Šta je urađeno uz AI:** izbor primjera, kod svih verzija (`src/pipeline.py`),
skripte za profilisanje, mjerenje, Dask i grafike, te struktura izvještaja.

**Šta sam uradila sama:** pokrenula sva mjerenja na svom računaru (tabele u ovom
izvještaju su moji rezultati), provjerila da sve verzije daju isti rezultat (✓ u tabelama),
prošla kroz objašnjenje svakog koraka i postavila projekat na GitHub.

**Zapažanje:** AI je dao ispravan i provjeren kod, ali sam morala razumjeti zašto
kumulativne sume rade i zašto dijelovi niza moraju da se preklapaju za `w-1` tačaka,
inače bi rezultati na granicama bili pogrešni.

## Struktura repozitorijuma

```
src/pipeline.py        sve implementacije (Python, NumPy, Numba, multiprocessing, particije)
profile_baseline.py    timeit + cProfile spore verzije
benchmark.py           poređenje verzija, tabela i grafik ubrzanja
make_data.py           generisanje velikog skupa podataka u particijama
dask_scaling.py        Dask skaliranje i mjerenje
run_all.py             pokreće sve i upisuje rezultate u README
results/               izlazni fajlovi (profil, CSV, grafici)
```

## Pokretanje

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py                    # sve odjednom, rezultati idu u README
```
