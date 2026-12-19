# Lab 4 – Testy statystyczne

Rozszerzenie EDA (Lab 2) i PCA (Lab 3) o weryfikację hipotez na tym samym zbiorze (emisje CO₂, energia, PKB).
Testy dla prób niezależnych wykonano na przekroju z 2019 r. (157 krajów, jedna obserwacja na kraj).
Zmiany w czasie przetestowano jako próby zależne.

| Plik | Opis |
|---|---|
| `testy.ipynb` | notebook z kodem i wynikami |
| `testy.html` | notebook wyeksportowany do HTML |
| `data/energy_co2.parquet` | dane z ETL Lab 1 |

| # | Hipoteza | Test | Decyzja |
|---|---|---|---|
| H1 | UE-27 vs inne kraje bogate – emisyjność prądu | t-Welcha, U Manna–Whitneya, moc testu | brak podstaw do odrzucenia H₀ (p = 0,096, moc 40%) |
| H2 | spadek CO₂ pc 2000→2019 w krajach bogatych | Wilcoxon / t dla prób zależnych | odrzucamy H₀ (−1,8 t/os.) |
| H3 | CO₂ pc a grupa dochodowa | ANOVA Welcha, Kruskal–Wallis, post hoc | odrzucamy H₀ (η² = 0,75) |
| H4 | udział OZE a region | Kruskal–Wallis + Dunn | odrzucamy H₀ (różni się tylko Bliski Wschód) |
| H5 | PKB pc ~ CO₂ pc; PKB pc ~ OZE | Spearman (+ Pearson, Kendall) z CI | ρ = 0,90 istotne; ρ = −0,12 nieistotne |
| H6 | atom a dochód | χ², Fisher | odrzucamy H₀ (V = 0,39, OR = 6,2) |
| H7 | outliery CO₂ pc | Rosner (generalized ESD) | 9 w skali surowej, 0 w log |

Dodatkowo: pseudoreplikacja w danych panelowych oraz korekta na wielokrotne testowanie (Holm, BH).

## Uruchomienie

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\jupyter notebook testy.ipynb
```
