# Lab 2 – Eksploracyjna analiza danych

EDA zbioru z Lab 1 (emisje CO₂, energia i PKB; panel kraj × rok, 2000–2022).
Zbiór analityczny: **3 585 obserwacji, 157 krajów, 11 zmiennych numerycznych**.

| Plik | Opis |
|---|---|
| `eda.ipynb` | notebook z kodem i wynikami |
| `eda.html` | ten sam notebook wyeksportowany do HTML (do oddania / podglądu bez Jupytera) |
| `data/energy_co2.parquet` | dane wyjściowe z ETL Lab 1 |

Zawartość: struktura i braki danych → statystyki opisowe → rozkłady (reguły binów, KDE, QQ, testy normalności,
transformacja log) → outliery (IQR, z-score, Grubbs, Mahalanobis + PCA, Isolation Forest, LOF) → zależności
(Pearson, Spearman, Kendall, distance correlation, korelacja cząstkowa, scatter z hue, pairplot, clustermap)
→ wnioski.

## Uruchomienie

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\jupyter notebook eda.ipynb
```
