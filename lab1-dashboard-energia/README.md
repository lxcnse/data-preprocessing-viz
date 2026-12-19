# Lab 1 – Dashboard: Transformacja energetyczna i emisje CO₂

Interaktywny dashboard w **Streamlit** odpowiadający na pytanie: *które kraje faktycznie odchodzą od paliw
kopalnych, jak szybko, i gdzie na tym tle jest Polska?*

## Uruchomienie

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python etl.py          # pobiera dane i tworzy data/processed/energy_co2.parquet
.venv\Scripts\streamlit run app.py   # http://localhost:8501
```

## Pliki

| Plik | Rola |
|---|---|
| `etl.py` | Extract (3 źródła) → Transform (filtrowanie, 2 joiny, wskaźniki pochodne) → Load (parquet) |
| `app.py` | Dashboard: README, Przegląd, Miks energetyczny, Rozkłady i zależności, Porównania, Obserwacje |
| `data/processed/energy_co2.parquet` | Wynik ETL (dołączony, żeby dashboard działał bez pobierania) |

## Źródła

1. [OWID CO₂ dataset](https://github.com/owid/co2-data) – emisje, ludność, PKB
2. [OWID Energy dataset](https://github.com/owid/energy-data) – miks energetyczny, OZE, emisyjność prądu
3. [World Bank Country API](https://api.worldbank.org/v2/country) – region, grupa dochodowa

Łączenie: CO₂ ⟕ Energy po (`iso_code`, `year`), następnie ⋈ World Bank po `iso_code`.
Szczegóły metryk i logiki agregacji – zakładka **README** w samym dashboardzie.

## Pokrycie wymagań z instrukcji

- **README** z kontekstem, źródłami, logiką łączenia i definicjami metryk – zakładka 📖
- **Wiele źródeł** z opisanym joinem – 3 źródła, 2 joiny
- **Hierarchia** – KPI → mapa/trend → miks → statystyka → porównania szczegółowe
- **Różne wizualizacje** – scorecardy, mapa (choropleth), linie, pole skumulowane, słupki, histogram,
  boxplot, wykres CI, scatter z regresją, heatmapa korelacji, heatmapa r/r, tabele
- **Filtry** – globalne (lata, UE-27, region, dochód, min. ludność, kraj fokusowy) + własne kontrolki w każdej sekcji
- **Formy metryk** – absolutne (Mt), względne (t/os., g/kWh, %), wzrostu (% zmiany, CAGR, p.p., indeks, r/r)
- **Opcjonalne** – eksport CSV, mapa, przedziały ufności, test Kruskala-Wallisa, korelacje Pearson/Spearman,
  analiza decouplingu, proces ETL, sekcja obserwacji generowana z danych
