from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.transport_analyzer.analytics.aggregations import (
    aggregate_cost_by_carrier,
    aggregate_cost_by_destination,
    aggregate_monthly_transport,
    aggregate_transport_mix,
    aggregate_weighted_cost_per_km_by_route,
)
from src.transport_analyzer.analytics.filters import filter_transport_data
from src.transport_analyzer.analytics.kpi import calculate_kpis
from src.transport_analyzer.data.repository import (
    DEFAULT_DATA_PATH,
    load_transport_data,
)
from src.transport_analyzer.services.settings import (
    default_filter_values,
    get_session_settings,
)


BACKGROUND_COLOR = "#0F172A"
PANEL_COLOR = "#1E293B"
BLUE = "#3B82F6"
GREEN = "#22C55E"
ORANGE = "#F59E0B"
RED = "#EF4444"
TEXT_COLOR = "#F8FAFC"

st.set_page_config(
    page_title="Pulpit analityczny | AI Transport Cost Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    [data-testid="stMetric"] {{
        background: {PANEL_COLOR};
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 16px 18px;
    }}
    [data-testid="stMetricLabel"] {{ color: #CBD5E1; }}
    [data-testid="stMetricValue"] {{ color: {TEXT_COLOR}; }}
    .anomaly-kpi {{
        background: {PANEL_COLOR};
        border: 1px solid {RED};
        border-radius: 12px;
        padding: 16px 18px;
        min-height: 92px;
    }}
    .anomaly-kpi-label {{ color: {RED}; font-size: 0.875rem; }}
    .anomaly-kpi-value {{ color: {TEXT_COLOR}; font-size: 1.8rem; font-weight: 600; }}
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    app_settings = get_session_settings(st.session_state)
except ValueError as error:
    st.error(f"Ustawienia aplikacji są nieprawidłowe: {error}")
    st.stop()
default_filters = default_filter_values(app_settings)


def format_eur(value: float | None, decimals: int = 2) -> str:
    if value is None:
        return "—"
    whole, _, fractional = f"{value:,.{decimals}f}".partition(".")
    decimal_part = f",{fractional}" if decimals else ""
    return f"{whole.replace(',', ' ')}{decimal_part} €"


def style_figure(figure, height: int = 360):
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor=BACKGROUND_COLOR,
        plot_bgcolor=PANEL_COLOR,
        font_color=TEXT_COLOR,
        height=height,
        margin={"l": 16, "r": 16, "t": 42, "b": 16},
        legend_title_text="",
    )
    figure.update_xaxes(gridcolor="rgba(148, 163, 184, 0.14)")
    figure.update_yaxes(gridcolor="rgba(148, 163, 184, 0.14)")
    return figure


st.title("Pulpit analityczny")
st.caption("Business Intelligence dla syntetycznych zleceń transportu drogowego")

csv_was_missing = not DEFAULT_DATA_PATH.is_file()
try:
    orders = load_transport_data()
except (OSError, ValueError, TypeError, KeyError, pd.errors.ParserError) as error:
    st.error(f"Nie można wczytać lub zweryfikować danych transportowych: {error}")
    st.stop()

if csv_was_missing:
    st.info(
        "Nie znaleziono pliku CSV. Repozytorium utworzyło nowy syntetyczny "
        "zestaw danych i zapisało go lokalnie."
    )

if not orders.empty:
    dates = pd.to_datetime(orders["transport_date"])
    minimum_date = dates.min().date()
    maximum_date = dates.max().date()
    country_options = sorted(
        set(orders["origin_country"]) | set(orders["destination_country"])
    )
    carrier_options = (
        orders[["carrier_id", "carrier_name"]]
        .drop_duplicates()
        .sort_values("carrier_name")
    )
    carrier_labels = dict(
        zip(carrier_options["carrier_id"], carrier_options["carrier_name"])
    )
else:
    minimum_date = maximum_date = None
    country_options = []
    carrier_options = pd.DataFrame(columns=["carrier_id", "carrier_name"])
    carrier_labels = {}

with st.sidebar:
    st.header("Filtry analizy")
    st.caption("Wszystkie wybrane filtry są stosowane łącznie.")

    date_selection = st.date_input(
        "Zakres dat",
        value=(minimum_date, maximum_date) if minimum_date else (),
        min_value=minimum_date,
        max_value=maximum_date,
    )
    selected_origins = st.multiselect(
        "Kraj załadunku",
        options=country_options,
        default=[
            value for value in default_filters["origin_countries"]
            if value in country_options
        ],
    )
    selected_destinations = st.multiselect(
        "Kraj dostawy",
        options=country_options,
        default=[
            value for value in default_filters["destination_countries"]
            if value in country_options
        ],
    )
    selected_carriers = st.multiselect(
        "Przewoźnik",
        options=carrier_options["carrier_id"].tolist(),
        default=carrier_options["carrier_id"].tolist(),
        format_func=lambda carrier_id: (
            f"{carrier_labels[carrier_id]} ({carrier_id})"
        ),
    )
    selected_types = st.multiselect(
        "Rodzaj transportu",
        options=("FTL", "LTL"),
        default=default_filters["transport_types"],
    )

if isinstance(date_selection, (tuple, list)):
    selected_date_range = date_selection or None
else:
    selected_date_range = (date_selection,)

try:
    filtered_orders = filter_transport_data(
        orders,
        date_range=selected_date_range,
        origin_countries=selected_origins,
        destination_countries=selected_destinations,
        carrier_ids=selected_carriers,
        transport_types=selected_types,
    )
    kpis = calculate_kpis(filtered_orders)
except (ValueError, TypeError, KeyError) as error:
    st.error(f"Nie można wykonać analizy dla wybranych danych: {error}")
    st.stop()

st.caption(
    f"Zakres wyników: {kpis['transport_count']:,} zleceń. "
    "Anomalie są oznaczeniami dodanymi podczas generowania danych, "
    "a nie wynikiem modelu AI.".replace(",", " ")
)

kpi_cards = (
    ("Liczba transportów", f"{kpis['transport_count']:,}".replace(",", " "), None),
    (
        "Całkowity koszt transportu",
        format_eur(kpis["total_cost_eur"], app_settings["currency_decimals"]),
        None,
    ),
    (
        "Średni koszt zlecenia",
        format_eur(kpis["average_cost_eur"], app_settings["currency_decimals"]),
        None,
    ),
    (
        "Ważony średni koszt/km",
        format_eur(kpis["average_cost_per_km_eur"], app_settings["rate_decimals"]),
        "Suma kosztów podzielona przez sumę kilometrów.",
    ),
    ("Liczba przewoźników", str(kpis["carrier_count"]), None),
    ("Oznaczone anomalie", str(kpis["anomaly_count"]), None),
)

for row_start in (0, 3):
    metric_columns = st.columns(3)
    for column, (label, value, help_text) in zip(
        metric_columns, kpi_cards[row_start : row_start + 3]
    ):
        if label == "Oznaczone anomalie":
            column.markdown(
                (
                    '<div class="anomaly-kpi">'
                    f'<div class="anomaly-kpi-label">{label}</div>'
                    f'<div class="anomaly-kpi-value">{value}</div>'
                    "</div>"
                ),
                unsafe_allow_html=True,
            )
        else:
            column.metric(label, value, help=help_text)

st.caption(
    f"Średni koszt/km jest ważony: "
    f"{format_eur(kpis['average_cost_per_km_eur'], app_settings['rate_decimals'])} "
    "= suma kosztów / suma kilometrów. Nie jest to średnia z koszt/km poszczególnych zleceń."
)

st.subheader("Zlecenia po zastosowaniu filtrów")
table_columns = (
    "order_id",
    "transport_date",
    "carrier_name",
    "origin_country",
    "destination_country",
    "distance_km",
    "transport_type",
    "transport_cost_eur",
    "cost_per_km",
    "is_anomaly",
)
table_labels = {
    "order_id": "Numer zlecenia",
    "transport_date": "Data",
    "carrier_name": "Przewoźnik",
    "origin_country": "Kraj załadunku",
    "destination_country": "Kraj dostawy",
    "distance_km": "Odległość (km)",
    "transport_type": "Rodzaj transportu",
    "transport_cost_eur": "Koszt (EUR)",
    "cost_per_km": "Koszt/km (EUR)",
    "is_anomaly": "Anomalia syntetyczna",
}
table = filtered_orders.loc[:, table_columns].rename(columns=table_labels)
st.dataframe(
    table.head(app_settings["table_rows"]),
    width="stretch",
    height=360,
    hide_index=True,
    column_config={
        "Data": st.column_config.DateColumn("Data", format="YYYY-MM-DD"),
        "Odległość (km)": st.column_config.NumberColumn(
            "Odległość (km)", format="%d km"
        ),
        "Koszt (EUR)": st.column_config.NumberColumn(
            "Koszt (EUR)", format=f"€ %.{app_settings['currency_decimals']}f"
        ),
        "Koszt/km (EUR)": st.column_config.NumberColumn(
            "Koszt/km (EUR)", format=f"€ %.{app_settings['rate_decimals']}f"
        ),
        "Anomalia syntetyczna": st.column_config.CheckboxColumn(
            "Anomalia syntetyczna"
        ),
    },
)

if filtered_orders.empty:
    st.warning("Brak zleceń spełniających wybrane kryteria. Zmień filtry.")
    st.stop()

st.subheader("Analiza kosztów")

monthly = aggregate_monthly_transport(filtered_orders)
monthly["month_label"] = (
    pd.to_datetime(monthly["transport_date"]).dt.month.map(
        {
            1: "Sty",
            2: "Lut",
            3: "Mar",
            4: "Kwi",
            5: "Maj",
            6: "Cze",
            7: "Lip",
            8: "Sie",
            9: "Wrz",
            10: "Paź",
            11: "Lis",
            12: "Gru",
        }
    )
    + " "
    + pd.to_datetime(monthly["transport_date"]).dt.year.astype(str)
)
cost_by_month = px.line(
    monthly,
    x="month_label",
    y="total_cost_eur",
    markers=True,
    labels={"month_label": "Miesiąc", "total_cost_eur": "Koszt (EUR)"},
    title="Koszty transportu w czasie",
)
cost_by_month.update_traces(
    line={"color": BLUE, "width": 3},
    hovertemplate="%{x}<br>Koszt: %{y:,.2f} €<extra></extra>",
)

destination_costs = aggregate_cost_by_destination(filtered_orders)
cost_by_destination = px.bar(
    destination_costs,
    x="destination_country",
    y="total_cost_eur",
    labels={
        "destination_country": "Kraj dostawy",
        "total_cost_eur": "Łączny koszt (EUR)",
    },
    title="Łączne koszty według kraju dostawy",
    color_discrete_sequence=[BLUE],
)
cost_by_destination.update_traces(
    hovertemplate="%{x}<br>Koszt: %{y:,.2f} €<extra></extra>"
)

left, right = st.columns(2)
with left:
    st.plotly_chart(style_figure(cost_by_month), width="stretch")
with right:
    st.plotly_chart(style_figure(cost_by_destination), width="stretch")

mix = aggregate_transport_mix(filtered_orders)
transport_mix = px.pie(
    mix,
    names="transport_type",
    values="transport_count",
    hole=0.62,
    color="transport_type",
    color_discrete_map={"FTL": BLUE, "LTL": GREEN},
    labels={"transport_type": "Rodzaj transportu", "transport_count": "Zlecenia"},
    title="Struktura transportów FTL/LTL",
)
transport_mix.update_traces(
    textinfo="label+percent",
    hovertemplate="%{label}<br>Zlecenia: %{value}<br>Udział: %{percent}<extra></extra>",
)

carrier_costs = aggregate_cost_by_carrier(filtered_orders).sort_values(
    "total_cost_eur", ascending=True
)
carrier_cost_chart = px.bar(
    carrier_costs,
    x="total_cost_eur",
    y="carrier_name",
    orientation="h",
    labels={"carrier_name": "Przewoźnik", "total_cost_eur": "Łączny koszt (EUR)"},
    title="Łączna wartość zleceń według przewoźnika",
    color_discrete_sequence=[BLUE],
    custom_data=["transport_count"],
)
carrier_cost_chart.update_traces(
    hovertemplate=(
        "%{y}<br>Łączny koszt: %{x:,.2f} €"
        "<br>Liczba zleceń: %{customdata[0]}<extra></extra>"
    )
)

left, right = st.columns(2)
with left:
    st.plotly_chart(style_figure(transport_mix), width="stretch")
with right:
    st.plotly_chart(
        style_figure(carrier_cost_chart, height=520),
        width="stretch",
    )

route_costs = aggregate_weighted_cost_per_km_by_route(filtered_orders)
top_routes = (
    route_costs.groupby("route")["transport_count"]
    .sum()
    .nlargest(12)
    .index
)
route_chart_data = route_costs.loc[route_costs["route"].isin(top_routes)]
route_cost_chart = px.bar(
    route_chart_data,
    x="weighted_cost_per_km_eur",
    y="route",
    color="transport_type",
    barmode="group",
    orientation="h",
    labels={
        "route": "Kierunek",
        "weighted_cost_per_km_eur": "Ważony koszt/km (EUR)",
        "transport_type": "Rodzaj transportu",
    },
    title="Ważony koszt/km według kierunku — osobno FTL i LTL",
    color_discrete_map={"FTL": BLUE, "LTL": ORANGE},
    custom_data=["transport_count", "total_distance_km"],
)
route_cost_chart.update_traces(
    hovertemplate=(
        "%{y} · %{fullData.name}<br>Koszt/km: %{x:,.4f} €"
        "<br>Zlecenia: %{customdata[0]}"
        "<br>Łączny dystans: %{customdata[1]:,.0f} km<extra></extra>"
    )
)

monthly_volume = px.line(
    monthly,
    x="month_label",
    y="transport_count",
    markers=True,
    labels={"month_label": "Miesiąc", "transport_count": "Liczba zleceń"},
    title="Liczba transportów w czasie",
    color_discrete_sequence=[ORANGE],
)
monthly_volume.update_traces(
    hovertemplate="%{x}<br>Zlecenia: %{y}<extra></extra>"
)

st.caption(
    "Koszt/km dla kierunku to suma kosztów podzielona przez sumę kilometrów. "
    "FTL i LTL są pokazane oddzielnie; wartości opisują obserwowaną strukturę "
    "zleceń, a nie ranking ofert."
)
left, right = st.columns(2)
with left:
    st.plotly_chart(style_figure(route_cost_chart, height=560), width="stretch")
with right:
    st.plotly_chart(style_figure(monthly_volume), width="stretch")
