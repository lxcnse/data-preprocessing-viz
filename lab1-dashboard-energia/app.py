from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

DATA = Path(__file__).parent / "data" / "processed" / "energy_co2.parquet"

st.set_page_config(page_title="Transformacja energetyczna i CO₂", page_icon="⚡", layout="wide")

CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIV = ["#1757ac", "#6aabf1", "#efefef", "#f28a8b", "#c22e2f"]
GRID = "rgba(128,128,128,0.18)"

REGIONS = [
    "Europa i Azja Centralna", "Azja Wschodnia i Pacyfik", "Ameryka Północna", "Ameryka Łacińska i Karaiby",
    "Bliski Wschód i Afryka Płn.", "Azja Południowa", "Afryka Subsaharyjska",
]
REGION_COLOR = dict(zip(REGIONS, CAT))
INCOME_ORDER = ["Niski", "Niższy średni", "Wyższy średni", "Wysoki"]
INCOME_COLOR = dict(zip(INCOME_ORDER, ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]))
SOURCE_COLOR = {
    "Węgiel": "#8b5a2b", "Gaz": "#f47230", "Atom": "#6a4ce2", "Woda": "#257de0",
    "Wiatr": "#00b894", "Słońce": "#f2a600", "Pozostałe": "#9c9c9c",
}

METRICS = {
    "co2": ("Emisja CO₂", "Mt"),
    "co2_per_capita": ("CO₂ na mieszkańca", "t/os."),
    "co2_per_gdp": ("Emisyjność PKB", "kg CO₂/$"),
    "renewables_share_elec": ("Udział OZE w produkcji prądu", "%"),
    "coal_share_elec": ("Udział węgla w produkcji prądu", "%"),
    "carbon_intensity_elec": ("Emisyjność prądu", "g CO₂/kWh"),
    "renewables_share_energy": ("Udział OZE w energii pierwotnej", "%"),
    "energy_per_capita_kwh": ("Zużycie energii na mieszkańca", "kWh/os."),
    "gdp_per_capita": ("PKB na mieszkańca (PPP, $ 2011)", "$"),
}


def label(col: str) -> str:
    name, unit = METRICS.get(col, (col, ""))
    return f"{name} [{unit}]" if unit else name


def style(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None) if legend else None,
        showlegend=legend,
        font=dict(size=13),
        title_font=dict(size=15),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def fmt(v: float, dec: int = 1, suffix: str = "") -> str:
    if v is None or pd.isna(v):
        return "–"
    return f"{v:,.{dec}f}".replace(",", " ") + suffix


def wavg(d: pd.DataFrame, col: str, w: str) -> float:
    m = d[[col, w]].dropna()
    return float(np.average(m[col], weights=m[w])) if len(m) and m[w].sum() > 0 else np.nan


@st.cache_data
def load() -> pd.DataFrame:
    return pd.read_parquet(DATA)


if not DATA.exists():
    st.error("Brak danych. Uruchom najpierw: `python etl.py`")
    st.stop()

df_all = load()
YMIN, YMAX = int(df_all["year"].min()), int(df_all["year"].max())

with st.sidebar:
    st.header("Filtry globalne")
    st.caption("Działają na wszystkie sekcje. Każda sekcja ma też własne kontrolki.")
    y0, y1 = st.slider("Zakres lat", YMIN, YMAX, (2000, 2024))
    eu_only = st.toggle("Tylko kraje UE-27", value=False)
    regions = st.multiselect("Region (Bank Światowy)", REGIONS, default=REGIONS)
    incomes = st.multiselect("Grupa dochodowa", INCOME_ORDER, default=INCOME_ORDER)
    min_pop = st.number_input("Min. ludność [mln]", 0.0, 100.0, 1.0, step=0.5,
                              help="Odrzuca mikropaństwa, które zniekształcają wskaźniki per capita.")
    countries_all = sorted(df_all["country"].unique())
    focus = st.selectbox("Kraj fokusowy", countries_all, index=countries_all.index("Poland"))
    st.divider()
    st.caption("Dane: Our World in Data (Global Carbon Project, Energy Institute, Ember), Bank Światowy.")

mask = (
    df_all["region"].isin(regions)
    & df_all["income_group"].isin(incomes)
    & df_all["year"].between(y0, y1)
)
if eu_only:
    mask &= df_all["eu27"]
latest_pop = df_all.sort_values("year").groupby("iso_code")["population"].last()
big = latest_pop[latest_pop >= min_pop * 1e6].index
mask &= df_all["iso_code"].isin(big)
df = df_all[mask].copy()

if df.empty:
    st.warning("Filtry nie zwracają żadnych danych – poluzuj kryteria.")
    st.stop()

st.title("⚡ Transformacja energetyczna i emisje CO₂")
st.markdown(
    f"**Problem analityczny:** które kraje faktycznie odchodzą od paliw kopalnych, jak szybko, "
    f"i gdzie na tym tle jest **{focus}**? · Wybór: **{df['iso_code'].nunique()} krajów**, lata **{y0}–{y1}**"
)

tabs = st.tabs(["📖 README", "📊 Przegląd", "🔌 Miks energetyczny", "📈 Rozkłady i zależności",
                "⚖️ Porównania", "💡 Obserwacje"])

with tabs[0]:
    st.subheader("O dashboardzie")
    st.markdown(
        """
**Kontekst.** Unia Europejska zobowiązała się do neutralności klimatycznej do 2050 r., a Polska wciąż ma jeden
z najbardziej węglowych miksów elektroenergetycznych w Europie. Dashboard pozwala decydentowi (np. analitykowi
polityki energetycznej) odpowiedzieć na pytania:

1. Jak zmieniają się emisje CO₂ globalnie i w regionach — i czy rosną razem z gospodarką?
2. Jak szybko kraje zastępują węgiel źródłami odnawialnymi w produkcji prądu?
3. Jakie cechy krajów (dochód, region, zużycie energii) wiążą się z wyższymi emisjami?
4. Kto dokonał największej redukcji i gdzie na tym tle jest wybrany kraj?

**Struktura (od ogółu do szczegółu):** *Przegląd* (KPI + mapa + trend) → *Miks energetyczny* (struktura produkcji
prądu) → *Rozkłady i zależności* (statystyka, korelacje) → *Porównania* (ranking redukcji, decoupling, eksport) →
*Obserwacje* (wnioski generowane z bieżącego wyboru).
"""
    )
    st.subheader("Źródła danych i logika łączenia")
    st.markdown(
        """
| # | Źródło | Zawartość | Klucz |
|---|---|---|---|
| 1 | [OWID CO₂ dataset](https://github.com/owid/co2-data) (Global Carbon Project, Maddison Project) | emisje CO₂ ogółem i wg paliwa, ludność, PKB | `iso_code`, `year` |
| 2 | [OWID Energy dataset](https://github.com/owid/energy-data) (Energy Institute Statistical Review, Ember) | zużycie energii pierwotnej, miks produkcji prądu, emisyjność prądu | `iso_code`, `year` |
| 3 | [World Bank Country API](https://api.worldbank.org/v2/country) | region geograficzny, grupa dochodowa | `iso_code` |

**Proces ETL** (`etl.py`):
- *Extract* — pobranie 2 plików CSV z GitHuba i JSON z API Banku Światowego do `data/raw/`.
- *Transform* — odrzucenie agregatów (kody `OWID_*`, regiony WB „Aggregates”), zawężenie do lat ≥ 1990,
  wybór i przemianowanie kolumn, tłumaczenie kategorii na polski.
  **Join 1:** CO₂ ⟕ Energy — *left join* po (`iso_code`, `year`), bo zbiór CO₂ ma pełniejsze pokrycie krajów.
  **Join 2:** wynik ⋈ World Bank — *inner join* po `iso_code` (zostają kraje z klasyfikacją WB; terytoria zależne odpadają).
  Wyliczenie wskaźników pochodnych: PKB per capita, udział węgla w emisjach, dynamika r/r.
- *Load* — zapis do `data/processed/energy_co2.parquet`, cache'owany w aplikacji (`st.cache_data`).
"""
    )
    st.subheader("Kluczowe metryki")
    st.markdown(
        """
| Metryka | Definicja | Forma |
|---|---|---|
| Emisja CO₂ | emisje z paliw kopalnych i przemysłu (bez LULUCF), Mt | wartość absolutna |
| CO₂ na mieszkańca | emisja / ludność, t | wartość względna |
| Emisyjność PKB | kg CO₂ na 1 $ PKB (PPP) | wartość względna |
| Udział OZE / węgla w prądzie | % produkcji energii elektrycznej | udział |
| Emisyjność prądu | g CO₂ na kWh wyprodukowanego prądu | wartość względna |
| Zmiana % | (wartość w roku końcowym / w roku początkowym − 1) × 100 | wskaźnik wzrostu |
| CAGR | średnioroczne tempo zmian: (koniec/początek)^(1/n) − 1 | wskaźnik wzrostu |
| Zmiana w p.p. | różnica udziałów (punkty procentowe) | wskaźnik wzrostu |

**Agregaty** dla grup krajów: sumy dla wielkości absolutnych; udziały i emisyjność prądu ważone produkcją prądu;
CO₂ per capita = suma emisji / suma ludności.

**Ograniczenia:** PKB w zbiorze OWID kończy się na 2022 r., dane miksu energii dla ostatniego roku są niepełne
(część krajów raportuje z opóźnieniem). Emisje są terytorialne (produkcyjne), nie konsumpcyjne.
"""
    )

with tabs[1]:
    st.subheader("Najważniejsze wskaźniki")
    c_left, c_right = st.columns([3, 1])
    with c_right:
        kpi_year = st.selectbox("Rok KPI", list(range(y1, y0 - 1, -1)), key="kpi_year",
                                help="Ostatni rok bywa niekompletny dla miksu energii.")
    base_year = y0
    cur = df[df["year"] == kpi_year]
    base = df[df["year"] == base_year]
    common = set(cur.dropna(subset=["co2"])["iso_code"]) & set(base.dropna(subset=["co2"])["iso_code"])
    co2_cur = cur[cur["iso_code"].isin(common)]["co2"].sum()
    co2_base = base[base["iso_code"].isin(common)]["co2"].sum()
    pc_cur = co2_cur * 1e6 / cur[cur["iso_code"].isin(common)]["population"].sum()
    pc_base = co2_base * 1e6 / base[base["iso_code"].isin(common)]["population"].sum()
    res_cur, res_base = wavg(cur, "renewables_share_elec", "electricity_twh"), wavg(base, "renewables_share_elec", "electricity_twh")
    ci_cur, ci_base = wavg(cur, "carbon_intensity_elec", "electricity_twh"), wavg(base, "carbon_intensity_elec", "electricity_twh")

    k = st.columns(4)
    k[0].metric(f"Emisja CO₂ ({kpi_year})", fmt(co2_cur / 1000, 2, " Gt"),
                f"{(co2_cur / co2_base - 1) * 100:+.1f}% vs {base_year}", delta_color="inverse")
    k[1].metric("CO₂ na mieszkańca", fmt(pc_cur, 2, " t"),
                f"{(pc_cur / pc_base - 1) * 100:+.1f}% vs {base_year}", delta_color="inverse")
    k[2].metric("Udział OZE w prądzie", fmt(res_cur, 1, "%"), f"{res_cur - res_base:+.1f} p.p. vs {base_year}")
    k[3].metric("Emisyjność prądu", fmt(ci_cur, 0, " g/kWh"),
                f"{(ci_cur / ci_base - 1) * 100:+.1f}% vs {base_year}", delta_color="inverse")

    fcur = df_all[(df_all["country"] == focus) & (df_all["year"] == kpi_year)]
    if not fcur.empty:
        r = fcur.iloc[0]
        st.caption(
            f"**{focus} w {kpi_year}:** {fmt(r['co2'], 1)} Mt CO₂ · {fmt(r['co2_per_capita'], 2)} t/os. · "
            f"OZE {fmt(r['renewables_share_elec'], 1)}% prądu · węgiel {fmt(r['coal_share_elec'], 1)}% prądu · "
            f"{fmt(r['carbon_intensity_elec'], 0)} g CO₂/kWh"
        )

    st.divider()
    m1, m2 = st.columns([2, 3])
    with m1:
        st.markdown("##### Gdzie emisje / transformacja są największe?")
        map_metric = st.selectbox("Metryka na mapie", list(METRICS), index=1, format_func=label, key="map_metric")
        map_year = st.slider("Rok mapy", y0, y1, min(y1, 2023), key="map_year")
    md = df[df["year"] == map_year].dropna(subset=[map_metric])
    good_high = map_metric in ("renewables_share_elec", "renewables_share_energy")
    fig = px.choropleth(
        md, locations="iso_code", color=map_metric, hover_name="country",
        color_continuous_scale=SEQ if not good_high else ["#f7fcf5", "#a1d99b", "#41ab5d", "#006d2c"],
        range_color=(md[map_metric].quantile(0.02), md[map_metric].quantile(0.98)),
        labels={map_metric: METRICS[map_metric][1]},
        hover_data={"iso_code": False, map_metric: ":.2f", "region": True},
    )
    fig.update_geos(showframe=False, showcoastlines=False, projection_type="natural earth",
                    bgcolor="rgba(0,0,0,0)", showcountries=True, countrycolor="rgba(128,128,128,0.4)")
    fig.update_layout(title=f"{label(map_metric)}, {map_year}", geo=dict(lakecolor="rgba(0,0,0,0)"))
    if eu_only:
        fig.update_geos(scope="europe")
    with m1:
        top = md.nlargest(8, map_metric)[["country", map_metric]]
        st.markdown("**Top 8**")
        st.dataframe(top, hide_index=True, width="stretch",
                     column_config={"country": "Kraj", map_metric: st.column_config.NumberColumn(METRICS[map_metric][1], format="%.2f")})
    with m2:
        st.plotly_chart(style(fig, 480, legend=False), width="stretch")

    st.markdown("##### Jak zmieniają się emisje w regionach?")
    t1, t2 = st.columns([1, 4])
    with t1:
        trend_mode = st.radio("Forma", ["Wartość absolutna [Mt]", "Indeks (rok początkowy = 100)", "Udział w sumie [%]"],
                              key="trend_mode")
    reg = df.groupby(["year", "region"], as_index=False)["co2"].sum()
    if trend_mode.startswith("Indeks"):
        b = reg[reg["year"] == y0].set_index("region")["co2"]
        reg["val"] = reg["co2"] / reg["region"].map(b) * 100
        ylab = f"Indeks ({y0} = 100)"
    elif trend_mode.startswith("Udział"):
        reg["val"] = reg["co2"] / reg.groupby("year")["co2"].transform("sum") * 100
        ylab = "% emisji wybranych krajów"
    else:
        reg["val"] = reg["co2"]
        ylab = "Mt CO₂"
    fig = px.line(reg, x="year", y="val", color="region", color_discrete_map=REGION_COLOR,
                  category_orders={"region": REGIONS}, labels={"val": ylab, "year": "Rok", "region": "Region"})
    fig.update_traces(line_width=2, hovertemplate="%{y:,.1f}")
    fig.update_layout(hovermode="x unified")
    with t2:
        st.plotly_chart(style(fig, 380), width="stretch")

with tabs[2]:
    st.subheader("Struktura produkcji energii elektrycznej")
    a1, a2 = st.columns([1, 4])
    with a1:
        mix_country = st.selectbox("Kraj", countries_all, index=countries_all.index(focus), key="mix_country")
        mix_mode = st.radio("Pokaż", ["Udział [%]", "Produkcja [TWh]"], key="mix_mode")
    mix = df_all[(df_all["country"] == mix_country) & df_all["year"].between(y0, y1)].copy()
    share_cols = {"coal_share_elec": "Węgiel", "gas_share_elec": "Gaz", "nuclear_share_elec": "Atom",
                  "hydro_share_elec": "Woda", "wind_share_elec": "Wiatr", "solar_share_elec": "Słońce"}
    mix = mix.dropna(subset=["coal_share_elec"])
    if mix.empty:
        a2.info("Brak danych o miksie dla tego kraju.")
    else:
        mix["Pozostałe"] = (100 - mix[list(share_cols)].fillna(0).sum(axis=1)).clip(lower=0)
        long = mix.rename(columns=share_cols).melt(id_vars=["year", "electricity_twh"],
                                                   value_vars=list(SOURCE_COLOR), var_name="Źródło", value_name="udział")
        if mix_mode.startswith("Produkcja"):
            long["val"] = long["udział"] * long["electricity_twh"] / 100
            yl = "TWh"
        else:
            long["val"] = long["udział"]
            yl = "% produkcji prądu"
        fig = px.area(long, x="year", y="val", color="Źródło", color_discrete_map=SOURCE_COLOR,
                      category_orders={"Źródło": list(SOURCE_COLOR)}, labels={"val": yl, "year": "Rok"},
                      title=f"{mix_country}: z czego powstaje prąd?")
        fig.update_traces(line_width=0.5, hovertemplate="%{y:.1f}")
        fig.update_layout(hovermode="x unified")
        a2.plotly_chart(style(fig, 420), width="stretch")

    st.divider()
    b1, b2 = st.columns(2)
    with b1:
        st.markdown("##### Kto ma najczystszy / najbrudniejszy prąd?")
        rk1, rk2, rk3 = st.columns(3)
        rank_metric = rk1.selectbox("Metryka", ["renewables_share_elec", "coal_share_elec", "carbon_intensity_elec",
                                                "nuclear_share_elec"], format_func=lambda c: METRICS.get(c, ("Udział atomu w prądzie",))[0],
                                    key="rank_metric")
        rank_n = rk2.slider("Liczba krajów", 5, 30, 15, key="rank_n")
        rank_dir = rk3.radio("Kolejność", ["Najwyższe", "Najniższe"], key="rank_dir")
        ry = min(y1, 2024)
        rd = df[(df["year"] == ry)].dropna(subset=[rank_metric])
        rd = rd.nlargest(rank_n, rank_metric) if rank_dir == "Najwyższe" else rd.nsmallest(rank_n, rank_metric)
        rd = rd.sort_values(rank_metric)
        rd["kolor"] = np.where(rd["country"] == focus, "Kraj fokusowy", "Pozostałe")
        fig = px.bar(rd, x=rank_metric, y="country", orientation="h", color="kolor",
                     color_discrete_map={"Kraj fokusowy": CAT[1], "Pozostałe": CAT[0]},
                     labels={rank_metric: METRICS.get(rank_metric, ("Udział atomu", "%"))[1], "country": ""},
                     title=f"Ranking, {ry}")
        fig.update_traces(hovertemplate="%{y}: %{x:.1f}<extra></extra>", marker_line_width=0)
        st.plotly_chart(style(fig, 30 * rank_n + 120, legend=False), width="stretch")
    with b2:
        st.markdown("##### Jak szybko rośnie udział OZE? — porównanie krajów")
        default_cmp = [c for c in [focus, "Germany", "Czechia", "Spain", "China", "United States"] if c in countries_all]
        cmp = st.multiselect("Kraje (maks. 8)", countries_all, default=default_cmp, max_selections=8, key="cmp_res")
        cmp_metric = st.selectbox("Metryka", ["renewables_share_elec", "coal_share_elec", "carbon_intensity_elec",
                                              "co2_per_capita"], format_func=label, key="cmp_metric")
        cd = df_all[df_all["country"].isin(cmp) & df_all["year"].between(y0, y1)]
        colors = {c: CAT[i % 8] for i, c in enumerate(cmp)}
        fig = px.line(cd, x="year", y=cmp_metric, color="country", color_discrete_map=colors,
                      labels={cmp_metric: METRICS[cmp_metric][1], "year": "Rok", "country": "Kraj"})
        fig.update_traces(line_width=2, hovertemplate="%{y:.1f}")
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(style(fig, 470), width="stretch")

with tabs[3]:
    st.subheader("Rozkłady i zależności")
    d1, d2, d3 = st.columns(3)
    dist_metric = d1.selectbox("Zmienna", list(METRICS), index=1, format_func=label, key="dist_metric")
    dist_year = d2.slider("Rok", y0, y1, min(y1, 2022), key="dist_year")
    group_by = d3.radio("Grupowanie", ["Region", "Grupa dochodowa"], horizontal=True, key="group_by")
    gcol = "region" if group_by == "Region" else "income_group"
    gorder = REGIONS if gcol == "region" else INCOME_ORDER
    gcolors = REGION_COLOR if gcol == "region" else INCOME_COLOR
    dd = df[df["year"] == dist_year].dropna(subset=[dist_metric])
    gorder = [g for g in gorder if g in set(dd[gcol])]

    h1, h2 = st.columns(2)
    with h1:
        log_x = st.checkbox("Skala logarytmiczna", value=dist_metric in ("co2", "co2_per_capita", "gdp_per_capita",
                                                                          "energy_per_capita_kwh"), key="logx")
        hd = dd[dd[dist_metric] > 0] if log_x else dd
        tr = (lambda v: np.log10(v)) if log_x else (lambda v: v)
        xlab = f"log₁₀ {label(dist_metric)}" if log_x else label(dist_metric)
        fig = px.histogram(x=tr(hd[dist_metric]), nbins=30, color_discrete_sequence=[CAT[0]],
                           labels={"x": xlab}, title="Jak rozkładają się kraje?")
        fv = hd.loc[hd["country"] == focus, dist_metric]
        if len(fv):
            fig.add_vline(x=float(tr(fv.iloc[0])), line_color=CAT[1], line_width=2,
                          annotation_text=focus, annotation_position="top")
        fig.add_vline(x=float(tr(hd[dist_metric].median())), line_dash="dot", line_color="gray",
                      annotation_text="mediana", annotation_position="bottom right")
        fig.update_traces(marker_line_width=1, marker_line_color="rgba(128,128,128,0.4)",
                          hovertemplate="%{x}<br>%{y} krajów<extra></extra>")
        fig.update_yaxes(title="Liczba krajów")
        st.plotly_chart(style(fig, 400, legend=False), width="stretch")
    with h2:
        fig = px.box(dd, x=gcol, y=dist_metric, color=gcol, color_discrete_map=gcolors, points="all",
                     hover_name="country", category_orders={gcol: gorder}, log_y=log_x,
                     labels={dist_metric: label(dist_metric), gcol: ""}, title=f"Czy {group_by.lower()} różnicuje wartości?")
        fig.update_traces(marker_size=5, jitter=0.4)
        fig.update_xaxes(tickangle=-25)
        st.plotly_chart(style(fig, 400, legend=False), width="stretch")

    st.markdown("##### Średnia w grupach z 95% przedziałem ufności (t-Studenta)")
    rows = []
    for g in gorder:
        v = dd.loc[dd[gcol] == g, dist_metric].dropna()
        if len(v) >= 2:
            m, se = v.mean(), stats.sem(v)
            lo, hi = stats.t.interval(0.95, len(v) - 1, loc=m, scale=se)
            rows.append({"Grupa": g, "n": len(v), "Średnia": m, "Mediana": v.median(), "95% CI od": lo, "95% CI do": hi})
    ci = pd.DataFrame(rows)
    e1, e2 = st.columns([3, 2])
    if not ci.empty:
        fig = go.Figure()
        for _, r in ci.iterrows():
            fig.add_trace(go.Scatter(
                x=[r["Średnia"]], y=[r["Grupa"]], mode="markers", marker=dict(size=10, color=gcolors[r["Grupa"]]),
                error_x=dict(type="data", symmetric=False, array=[r["95% CI do"] - r["Średnia"]],
                             arrayminus=[r["Średnia"] - r["95% CI od"]], thickness=2, width=6),
                name=r["Grupa"], hovertemplate=f"{r['Grupa']}<br>średnia %{{x:.2f}}<br>CI [{r['95% CI od']:.2f}; {r['95% CI do']:.2f}]<br>n={r['n']}<extra></extra>",
            ))
        fig.update_yaxes(categoryorder="array", categoryarray=gorder[::-1])
        fig.update_xaxes(title=label(dist_metric), gridcolor=GRID, showgrid=True)
        e1.plotly_chart(style(fig, 60 * len(ci) + 80, legend=False), width="stretch")
        groups = [dd.loc[dd[gcol] == g, dist_metric].dropna() for g in ci["Grupa"]]
        if len(groups) >= 2:
            h, p = stats.kruskal(*groups)
            e2.metric("Test Kruskala-Wallisa (H)", f"{h:.1f}", f"p = {p:.2g}", delta_color="off")
            e2.caption("H₀: rozkłady we wszystkich grupach są takie same. "
                       + ("**p < 0,05 → grupy różnią się istotnie.**" if p < 0.05 else "p ≥ 0,05 → brak podstaw do odrzucenia H₀."))
        e2.dataframe(ci.round(2), hide_index=True, width="stretch")

    st.divider()
    st.markdown("##### Czy bogatsze kraje emitują więcej?")
    s1, s2, s3 = st.columns(3)
    sx = s1.selectbox("Oś X", list(METRICS), index=8, format_func=label, key="sx")
    sy = s2.selectbox("Oś Y", list(METRICS), index=1, format_func=label, key="sy")
    s_log = s3.checkbox("Osie logarytmiczne", value=True, key="slog")
    sd = df[df["year"] == dist_year].dropna(subset=[sx, sy])
    if s_log:
        sd = sd[(sd[sx] > 0) & (sd[sy] > 0)]
    fig = px.scatter(sd, x=sx, y=sy, color="income_group", size="population", size_max=45, hover_name="country",
                     color_discrete_map=INCOME_COLOR, category_orders={"income_group": INCOME_ORDER},
                     log_x=s_log, log_y=s_log, labels={sx: label(sx), sy: label(sy), "income_group": "Dochód"})
    fig.update_traces(marker_line_width=1, marker_line_color="white")
    if len(sd) > 3:
        xv = np.log10(sd[sx]) if s_log else sd[sx]
        yv = np.log10(sd[sy]) if s_log else sd[sy]
        lr = stats.linregress(xv, yv)
        xs = np.linspace(xv.min(), xv.max(), 50)
        ys = lr.intercept + lr.slope * xs
        fig.add_trace(go.Scatter(x=10 ** xs if s_log else xs, y=10 ** ys if s_log else ys, mode="lines",
                                 line=dict(color="gray", dash="dash", width=2), name=f"Regresja (R² = {lr.rvalue ** 2:.2f})",
                                 hoverinfo="skip"))
    fr = sd[sd["country"] == focus]
    if not fr.empty:
        fig.add_annotation(x=np.log10(fr[sx].iloc[0]) if s_log else fr[sx].iloc[0],
                           y=np.log10(fr[sy].iloc[0]) if s_log else fr[sy].iloc[0],
                           text=focus, showarrow=True, arrowhead=0, ax=30, ay=-30)
    st.plotly_chart(style(fig, 480), width="stretch")

    st.markdown("##### Które wskaźniki idą w parze? — macierz korelacji")
    c1, c2 = st.columns([1, 3])
    corr_method = c1.radio("Metoda", ["spearman", "pearson"], format_func=str.capitalize, key="corr_method",
                           help="Spearman jest odporny na skośne rozkłady i wartości odstające.")
    corr_vars = c1.multiselect("Zmienne", list(METRICS), default=list(METRICS), format_func=lambda c: METRICS[c][0],
                               key="corr_vars")
    if len(corr_vars) >= 2:
        cm = df[df["year"] == dist_year][corr_vars].corr(method=corr_method)
        names = [METRICS[c][0] for c in corr_vars]
        fig = go.Figure(go.Heatmap(z=cm.values, x=names, y=names, zmin=-1, zmax=1, colorscale=DIV[::-1],
                                   text=np.round(cm.values, 2), texttemplate="%{text}", textfont=dict(size=11),
                                   hovertemplate="%{y} × %{x}<br>r = %{z:.2f}<extra></extra>", xgap=2, ygap=2))
        fig.update_xaxes(tickangle=-35)
        fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
        c2.plotly_chart(style(fig, 520, legend=False), width="stretch")

with tabs[4]:
    st.subheader("Kto zredukował emisje najbardziej?")
    p1, p2, p3 = st.columns(3)
    cmp_y0 = p1.selectbox("Rok bazowy", list(range(y0, y1)), index=0, key="cmp_y0")
    cmp_y1 = p2.selectbox("Rok końcowy", list(range(y1, cmp_y0, -1)), index=0, key="cmp_y1")
    min_co2 = p3.number_input("Min. emisja w roku bazowym [Mt]", 0, 1000, 20, key="min_co2",
                              help="Pomija małych emitentów, u których zmiany procentowe są losowe.")

    def snapshot(y: int) -> pd.DataFrame:
        return df[df["year"] == y].set_index("country")

    s0, s1_ = snapshot(cmp_y0), snapshot(cmp_y1)
    comp = pd.DataFrame({
        "Region": s1_["region"],
        f"CO₂ {cmp_y0} [Mt]": s0["co2"],
        f"CO₂ {cmp_y1} [Mt]": s1_["co2"],
    }).dropna()
    comp = comp[comp[f"CO₂ {cmp_y0} [Mt]"] >= min_co2]
    n = cmp_y1 - cmp_y0
    comp["Zmiana [Mt]"] = comp[f"CO₂ {cmp_y1} [Mt]"] - comp[f"CO₂ {cmp_y0} [Mt]"]
    comp["Zmiana [%]"] = (comp[f"CO₂ {cmp_y1} [Mt]"] / comp[f"CO₂ {cmp_y0} [Mt]"] - 1) * 100
    comp["CAGR [%]"] = ((comp[f"CO₂ {cmp_y1} [Mt]"] / comp[f"CO₂ {cmp_y0} [Mt]"]) ** (1 / n) - 1) * 100
    comp["CO₂/os. [t]"] = s1_["co2_per_capita"]
    comp["OZE w prądzie [%]"] = s1_["renewables_share_elec"]
    comp["Δ OZE [p.p.]"] = s1_["renewables_share_elec"] - s0["renewables_share_elec"]
    comp = comp.sort_values("Zmiana [%]")

    q1, q2 = st.columns([2, 3])
    with q1:
        show_n = st.slider("Pokaż po N krajów z każdego końca", 5, 20, 10, key="show_n")
        extreme = pd.concat([comp.head(show_n), comp.tail(show_n)]).drop_duplicates()
        if focus in comp.index and focus not in extreme.index:
            extreme = pd.concat([extreme, comp.loc[[focus]]])
        extreme = extreme.sort_values("Zmiana [%]").reset_index(names="Kraj")
        extreme["kierunek"] = np.where(extreme["Kraj"] == focus, "fokus",
                                       np.where(extreme["Zmiana [%]"] < 0, "spadek", "wzrost"))
        fig = px.bar(extreme, x="Zmiana [%]", y="Kraj", orientation="h", color="kierunek",
                     color_discrete_map={"spadek": DIV[0], "wzrost": DIV[4], "fokus": CAT[1]},
                     title=f"Zmiana emisji CO₂ {cmp_y0}→{cmp_y1}", labels={"Kraj": ""})
        fig.update_traces(hovertemplate="%{y}: %{x:+.1f}%<extra></extra>")
        fig.add_vline(x=0, line_color="gray", line_width=1)
        st.plotly_chart(style(fig, 26 * len(extreme) + 120, legend=False), width="stretch")
    with q2:
        st.markdown("**Tabela szczegółowa** (sortowalna)")
        st.dataframe(
            comp.reset_index(names="Kraj"), hide_index=True, width="stretch", height=440,
            column_config={
                "Zmiana [%]": st.column_config.NumberColumn(format="%+.1f"),
                "CAGR [%]": st.column_config.NumberColumn(format="%+.2f"),
                "Δ OZE [p.p.]": st.column_config.NumberColumn(format="%+.1f"),
                "OZE w prądzie [%]": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%"),
            } | {c: st.column_config.NumberColumn(format="%.1f") for c in comp.columns if "[Mt]" in c or "/os." in c},
        )
        st.download_button("⬇️ Pobierz tabelę (CSV)", comp.round(3).to_csv().encode("utf-8-sig"),
                           f"zmiana_co2_{cmp_y0}_{cmp_y1}.csv", "text/csv")

    st.divider()
    st.markdown("##### Decoupling: czy gospodarka rośnie bez wzrostu emisji?")
    st.caption("Każdy punkt to kraj. Prawa dolna ćwiartka = **absolutny decoupling** (PKB ↑, CO₂ ↓). "
               "PKB dostępny do 2022 r.")
    dc_y1 = min(cmp_y1, 2022)
    g0, g1 = snapshot(cmp_y0), snapshot(dc_y1)
    dec = pd.DataFrame({
        "gdp_chg": (g1["gdp"] / g0["gdp"] - 1) * 100,
        "co2_chg": (g1["co2"] / g0["co2"] - 1) * 100,
        "co2": g1["co2"], "region": g1["region"],
    }).dropna()
    dec = dec[g0.loc[dec.index, "co2"] >= min_co2].reset_index(names="country")
    if dec.empty:
        st.info("Brak danych o PKB dla wybranego zakresu.")
    else:
        lim = dec[["gdp_chg", "co2_chg"]].quantile([0.02, 0.98])
        fig = px.scatter(dec, x="gdp_chg", y="co2_chg", color="region", size="co2", size_max=40, hover_name="country",
                         color_discrete_map=REGION_COLOR, category_orders={"region": REGIONS},
                         labels={"gdp_chg": f"Zmiana PKB {cmp_y0}→{dc_y1} [%]", "co2_chg": f"Zmiana CO₂ {cmp_y0}→{dc_y1} [%]",
                                 "region": "Region"})
        fig.update_traces(marker_line_width=1, marker_line_color="white")
        fig.add_hline(y=0, line_color="gray", line_width=1)
        fig.add_vline(x=0, line_color="gray", line_width=1)
        fig.add_shape(type="line", x0=-50, y0=-50, x1=float(lim["gdp_chg"].max()), y1=float(lim["gdp_chg"].max()),
                      line=dict(dash="dot", color="gray", width=1))
        fig.add_annotation(x=float(lim.loc[0.98, "gdp_chg"]), y=float(lim.loc[0.02, "co2_chg"]),
                           text="absolutny decoupling", showarrow=False, xanchor="right", font=dict(color="gray"))
        if focus in set(dec["country"]):
            fr = dec[dec["country"] == focus].iloc[0]
            fig.add_annotation(x=fr["gdp_chg"], y=fr["co2_chg"], text=focus, showarrow=True, arrowhead=0, ax=35, ay=-35)
        fig.update_xaxes(range=[float(lim["gdp_chg"].min()) - 10, float(lim["gdp_chg"].max()) + 10])
        fig.update_yaxes(range=[float(lim["co2_chg"].min()) - 10, float(lim["co2_chg"].max()) + 10])
        st.plotly_chart(style(fig, 520), width="stretch")
        share = (((dec["gdp_chg"] > 0) & (dec["co2_chg"] < 0)).mean()) * 100
        st.caption(f"Absolutny decoupling osiągnęło **{share:.0f}%** krajów z wyboru ({len(dec)} krajów).")

    st.divider()
    st.markdown("##### Dynamika emisji r/r w kraju i jego sąsiedztwie")
    hm_c = st.multiselect("Kraje", countries_all, max_selections=15, key="hm_c",
                          default=[c for c in [focus, "Germany", "Czechia", "Slovakia", "Lithuania", "Ukraine", "France",
                                               "United Kingdom", "Italy", "Spain"] if c in countries_all])
    hm = df_all[df_all["country"].isin(hm_c) & df_all["year"].between(max(y0, YMIN + 1), y1)]
    if not hm.empty:
        pv = hm.pivot_table(index="country", columns="year", values="co2_yoy_pct").reindex(hm_c)
        fig = go.Figure(go.Heatmap(z=pv.values, x=pv.columns, y=pv.index, colorscale=DIV, zmid=0, zmin=-15, zmax=15,
                                   colorbar=dict(title="% r/r"), xgap=2, ygap=2,
                                   hovertemplate="%{y}, %{x}: %{z:+.1f}%<extra></extra>"))
        fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
        st.plotly_chart(style(fig, 32 * len(pv) + 120, legend=False), width="stretch")

with tabs[5]:
    st.subheader("Obserwacje i interpretacja")
    st.caption("Liczby poniżej są wyliczane na bieżąco z aktywnych filtrów.")
    obs = []
    obs.append(f"**Skala.** W {kpi_year} wybrane kraje wyemitowały {co2_cur / 1000:.1f} Gt CO₂, "
               f"czyli {(co2_cur / co2_base - 1) * 100:+.0f}% względem {base_year}. Emisje per capita zmieniły się o "
               f"{(pc_cur / pc_base - 1) * 100:+.0f}% — różnica między tymi liczbami to efekt wzrostu ludności.")
    if not pd.isna(res_cur):
        obs.append(f"**Prąd się zazielenia szybciej niż energia ogółem.** Udział OZE w produkcji prądu wzrósł o "
                   f"{res_cur - res_base:.1f} p.p. (do {res_cur:.0f}%), a emisyjność kWh spadła o "
                   f"{(1 - ci_cur / ci_base) * 100:.0f}%. Transport i ciepło wciąż opierają się na paliwach kopalnych, "
                   f"dlatego udział OZE w energii pierwotnej jest wyraźnie niższy.")
    if not comp.empty:
        best = comp.index[0]
        obs.append(f"**Liderzy redukcji ({cmp_y0}→{cmp_y1}).** Największy spadek procentowy: **{best}** "
                   f"({comp.loc[best, 'Zmiana [%]']:+.0f}%). Największy wzrost: **{comp.index[-1]}** "
                   f"({comp.loc[comp.index[-1], 'Zmiana [%]']:+.0f}%).")
    fp = df_all[df_all["country"] == focus].set_index("year")
    if y0 in fp.index and kpi_year in fp.index:
        a, b = fp.loc[y0], fp.loc[kpi_year]
        obs.append(f"**{focus}.** Emisje {a['co2']:.0f} → {b['co2']:.0f} Mt ({(b['co2'] / a['co2'] - 1) * 100:+.0f}%); "
                   f"udział węgla w prądzie {a['coal_share_elec']:.0f}% → {b['coal_share_elec']:.0f}%, "
                   f"OZE {a['renewables_share_elec']:.0f}% → {b['renewables_share_elec']:.0f}%. "
                   f"Emisyjność prądu ({b['carbon_intensity_elec']:.0f} g/kWh) pozostaje "
                   + ("powyżej" if b["carbon_intensity_elec"] > ci_cur else "poniżej")
                   + f" średniej ważonej wyboru ({ci_cur:.0f} g/kWh).")
    for o in obs:
        st.markdown(f"- {o}")
    st.markdown(
        """
**Sugestie interpretacyjne**
- Silna dodatnia korelacja PKB per capita z CO₂ per capita (zakładka *Rozkłady*) słabnie w grupie krajów
  o wysokim dochodzie — to tam widać decoupling. Korelacja nie oznacza przyczynowości: wiele krajów „eksportuje”
  emisje, importując dobra przemysłowe (dane są terytorialne).
- Emisyjność prądu jest najlepszym pojedynczym wskaźnikiem postępu transformacji sektora energetycznego — reaguje
  szybciej niż emisje ogółem i nie zależy od wielkości kraju.
- Rok 2020 (pandemia) jest anomalią w wielu szeregach — przy liczeniu zmian warto unikać go jako roku bazowego
  lub końcowego.
- Kraje z dużym udziałem energetyki wodnej lub jądrowej (Norwegia, Francja, Szwecja) mają niską emisyjność
  niezależnie od tempa rozwoju wiatru i słońca — w rankingach OZE warto patrzeć też na udział atomu.
"""
    )
