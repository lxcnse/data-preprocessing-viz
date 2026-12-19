# Lab 3 – Redukcja wymiarowości

Rozszerzenie EDA z Lab 2 (emisje CO₂, energia i PKB; 3 585 obserwacji kraj × rok, 157 krajów) o metody redukcji wymiarowości.

| Plik | Opis |
|---|---|
| `pca.ipynb` | notebook z kodem i wynikami |
| `pca.html` | notebook wyeksportowany do HTML |
| `data/energy_co2.parquet` | dane z ETL Lab 1 |

Zawartość: przygotowanie danych (log + standaryzacja, wykrycie dokładnej współliniowości, test Bartletta, KMO) →
PCA (scree plot, Kaiser, analiza równoległa Horna, progi wariancji, błąd rekonstrukcji, **wybór k = 5, 95% wariancji**) →
interpretacja składowych (ładunki, wkłady, koło korelacji) → wizualizacje 2D/3D i trajektorie krajów →
PCA bez logarytmu (porównanie) → LDA → t-SNE i UMAP (trustworthiness) → klasyfikacja i K-means na składowych → wnioski.

## Uruchomienie

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\jupyter notebook pca.ipynb
```
