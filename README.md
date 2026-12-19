# Wstępne przetwarzanie i wizualizacja danych – laboratoria 1–4

Wszystkie laby pracują na jednym zbiorze danych: **emisje CO₂, energia i PKB krajów świata 1990–2025**
(Our World in Data – CO₂ i Energy, klasyfikacja krajów Banku Światowego). Zbiór przygotowuje proces ETL z Lab 1,
a kolejne laby budują na nim analizę.

| Lab | Folder | Zawartość |
|---|---|---|
| 1 – Interaktywne wizualizacje | `lab1-dashboard-energia/` | ETL (3 źródła, 2 złączenia) i dashboard Streamlit: KPI, mapa, miks energetyczny, rozkłady, korelacje, decoupling, obserwacje |
| 2 – Eksploracyjna analiza danych | `lab2-eda/` | struktura i braki, statystyki opisowe, rozkłady (KDE, QQ), outliery (IQR, Grubbs, Mahalanobis, Isolation Forest, LOF), korelacje (Pearson, Spearman, distance, cząstkowa) |
| 3 – Redukcja wymiarowości | `lab3-redukcja/` | PCA (dobór liczby składowych, ładunki, trajektorie krajów), LDA, t-SNE, UMAP, klasyfikacja i K-means na składowych |
| 4 – Testy statystyczne | `lab4-testy/` | t-Welch, Mann–Whitney, Wilcoxon, ANOVA Welcha, Kruskal–Wallis z post hoc, korelacje z CI, χ²/Fisher, Rosner, moc testu, korekta Holma |

Każdy lab ma własne `README.md` i `requirements.txt`. Notatniki są zapisane z wynikami, a wersje `.html` pozwalają je
przejrzeć bez Jupytera.

## Uruchomienie (przykład dla Lab 2)

```powershell
cd lab2-eda
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\jupyter notebook eda.ipynb
```

Dashboard z Lab 1: `.venv\Scripts\python etl.py`, a potem `.venv\Scripts\streamlit run app.py`.

## Źródła danych
* [Our World in Data – CO₂ and Greenhouse Gas Emissions](https://github.com/owid/co2-data) (CC BY 4.0)
* [Our World in Data – Energy](https://github.com/owid/energy-data) (CC BY 4.0)
* [World Bank – Country API](https://api.worldbank.org/v2/country)
