from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import truststore

truststore.inject_into_ssl()

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "energy_co2.parquet"

SOURCES = {
    "owid-co2.csv": "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
    "owid-energy.csv": "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv",
    "wb-countries.json": "https://api.worldbank.org/v2/country?format=json&per_page=400",
}

YEAR_MIN = 1990

CO2_COLS = {
    "country": "country",
    "year": "year",
    "iso_code": "iso_code",
    "population": "population",
    "gdp": "gdp",
    "co2": "co2",
    "co2_per_capita": "co2_per_capita",
    "co2_per_gdp": "co2_per_gdp",
    "coal_co2": "coal_co2",
    "oil_co2": "oil_co2",
    "gas_co2": "gas_co2",
    "cement_co2": "cement_co2",
    "total_ghg": "total_ghg",
}

ENERGY_COLS = {
    "iso_code": "iso_code",
    "year": "year",
    "primary_energy_consumption": "primary_energy_twh",
    "energy_per_capita": "energy_per_capita_kwh",
    "renewables_share_energy": "renewables_share_energy",
    "fossil_share_energy": "fossil_share_energy",
    "electricity_generation": "electricity_twh",
    "renewables_share_elec": "renewables_share_elec",
    "coal_share_elec": "coal_share_elec",
    "gas_share_elec": "gas_share_elec",
    "nuclear_share_elec": "nuclear_share_elec",
    "solar_share_elec": "solar_share_elec",
    "wind_share_elec": "wind_share_elec",
    "hydro_share_elec": "hydro_share_elec",
    "carbon_intensity_elec": "carbon_intensity_elec",
}

REGION_PL = {
    "Europe & Central Asia": "Europa i Azja Centralna",
    "East Asia & Pacific": "Azja Wschodnia i Pacyfik",
    "Latin America & Caribbean": "Ameryka Łacińska i Karaiby",
    "Middle East & North Africa": "Bliski Wschód i Afryka Płn.",
    "Middle East, North Africa, Afghanistan & Pakistan": "Bliski Wschód i Afryka Płn.",
    "North America": "Ameryka Północna",
    "South Asia": "Azja Południowa",
    "Sub-Saharan Africa": "Afryka Subsaharyjska",
}
INCOME_PL = {
    "High income": "Wysoki",
    "Upper middle income": "Wyższy średni",
    "Lower middle income": "Niższy średni",
    "Low income": "Niski",
}

EU27 = {
    "AUT", "BEL", "BGR", "HRV", "CYP", "CZE", "DNK", "EST", "FIN", "FRA", "DEU", "GRC", "HUN", "IRL",
    "ITA", "LVA", "LTU", "LUX", "MLT", "NLD", "POL", "PRT", "ROU", "SVK", "SVN", "ESP", "SWE",
}


def extract(force: bool = False) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        path = RAW / name
        if path.exists() and not force:
            print(f"[extract] {name}: jest lokalnie")
            continue
        print(f"[extract] pobieram {name} ...")
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)


def load_worldbank() -> pd.DataFrame:
    payload = json.loads((RAW / "wb-countries.json").read_text(encoding="utf-8"))
    rows = []
    for c in payload[1]:
        region = c["region"]["value"].strip()
        if region == "Aggregates":
            continue
        rows.append(
            {
                "iso_code": c["id"],
                "region": REGION_PL.get(region, region),
                "income_group": INCOME_PL.get(c["incomeLevel"]["value"].strip(), "Brak danych"),
            }
        )
    return pd.DataFrame(rows)


def transform() -> pd.DataFrame:
    co2 = pd.read_csv(RAW / "owid-co2.csv", usecols=list(CO2_COLS)).rename(columns=CO2_COLS)
    energy = pd.read_csv(RAW / "owid-energy.csv", usecols=list(ENERGY_COLS)).rename(columns=ENERGY_COLS)
    wb = load_worldbank()

    # tylko kraje (OWID trzyma też agregaty typu "World" bez kodu ISO lub z kodem OWID_*)
    is_country = lambda d: d["iso_code"].notna() & ~d["iso_code"].astype(str).str.startswith("OWID")
    co2 = co2[is_country(co2) & (co2["year"] >= YEAR_MIN)]
    energy = energy[is_country(energy) & (energy["year"] >= YEAR_MIN)]

    # JOIN 1: CO2 ⟕ Energy po (iso_code, year) – left join, bo CO2 ma pełniejsze pokrycie
    df = co2.merge(energy, on=["iso_code", "year"], how="left", validate="one_to_one")
    # JOIN 2: ⋈ World Bank po iso_code – inner, odrzuca terytoria bez klasyfikacji WB
    df = df.merge(wb, on="iso_code", how="inner", validate="many_to_one")

    df["eu27"] = df["iso_code"].isin(EU27)
    df["gdp_per_capita"] = df["gdp"] / df["population"]
    df["coal_share_co2"] = 100 * df["coal_co2"] / df["co2"]
    df = df.sort_values(["iso_code", "year"])
    df["co2_yoy_pct"] = df.groupby("iso_code")["co2"].pct_change(fill_method=None) * 100
    df = df.replace([np.inf, -np.inf], np.nan)
    df["year"] = df["year"].astype(int)
    return df.reset_index(drop=True)


def main() -> None:
    extract(force="--force" in sys.argv)
    df = transform()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(
        f"[load] {OUT.relative_to(ROOT)}: {len(df):,} wierszy, {df['iso_code'].nunique()} krajów, "
        f"lata {df['year'].min()}–{df['year'].max()}"
    )


if __name__ == "__main__":
    main()
