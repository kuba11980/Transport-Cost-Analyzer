from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.transport_analyzer.analytics.aggregations import (
    aggregate_monthly_transport,
    aggregate_weighted_cost_per_km_by_route,
)
from src.transport_analyzer.analytics.cost_analysis import (
    aggregate_cost_by_country,
    aggregate_cost_by_distance_band,
    aggregate_cost_by_route,
    aggregate_cost_by_transport_type,
    aggregate_total_cost_by_direction,
    compare_selected_periods,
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
TEXT_COLOR = "#F8FAFC"

st.set_page_config(
    page_title="Analiza kosztów | AI Transport Cost Analyzer",
    page_icon="📈",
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
    </style>
    """,
    unsafe_allow_html=True,
)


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


def format_eur(value: float | None, decimals: int = 2) -> str:
    if value is None or pd.isna(value):
        return "—"
    whole, _, fractional = f"{value:,.{decimals}f}".partition(".")
    decimal_part = f",{fractional}" if decimals else ""
    return f"{whole.replace(',', ' ')}{decimal_part} €"


try:
    app_settings = get_session_settings(st.session_state)
except ValueError as error:
    st.error(f"Ustawienia aplikacji są nieprawidłowe: {error}")
    st.stop()
default_filters = default_filter_values(app_settings)

st.title("Szczegółowa analiza kosztów")
st.caption(
    "Analiza opisowa syntetycznych zleceń. Łączny koszt i koszt jednostkowy "
    "są prezentowane osobno — wysoka suma nie oznacza najwyższej stawki/km."
)

csv_was_missing = not DEFAULT_DATA_PATH.is_file()
try:
    orders = load_transport_data()
except (OSError, ValueError, TypeError, KeyError, pd.errors.ParserError) as error:
    st.error(f"Nie można wczytać lub zweryfikować danych transportowych: {error}")
    st.stop()

if csv_was_missing:
    st.info("Nie znaleziono CSV. Utworzono nowy syntetyczny zestaw zleceń.")
if orders.empty:
    st.warning("Brak danych transportowych do analizy.")
    st.stop()

orders["transport_date"] = pd.to_datetime(orders["transport_date"])
minimum_date = orders["transport_date"].min().date()
maximum_date = orders["transport_date"].max().date()
country_options = sorted(
    set(orders["origin_country"]) | set(orders["destination_country"])
)
vehicle_options = sorted(orders["vehicle_type"].unique())
carrier_catalog = (
    orders.loc[:, ["carrier_id", "carrier_name"]]
    .drop_duplicates()
    .sort_values("carrier_name")
)
carrier_ids = carrier_catalog["carrier_id"].tolist()
carrier_labels = dict(zip(carrier_ids, carrier_catalog["carrier_name"]))
distance_min = int(orders["distance_km"].min())
distance_max = int(orders["distance_km"].max())

with st.sidebar:
    st.header("Filtry analizy")
    st.caption("Wszystkie aktywne filtry są stosowane łącznie.")
    date_selection = st.date_input(
        "Zakres dat",
        value=(minimum_date, maximum_date),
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
    selected_types = st.multiselect(
        "Rodzaj transportu",
        options=("FTL", "LTL"),
        default=default_filters["transport_types"],
    )
    selected_vehicles = st.multiselect(
        "Typ pojazdu",
        options=vehicle_options,
        default=vehicle_options,
    )
    selected_carriers = st.multiselect(
        "Przewoźnik",
        options=carrier_ids,
        default=carrier_ids,
        format_func=lambda carrier_id: (
            f"{carrier_labels[carrier_id]} ({carrier_id})"
        ),
    )
    selected_distance_range = st.slider(
        "Przedział odległości (km)",
        min_value=distance_min,
        max_value=distance_max,
        value=(distance_min, distance_max),
    )

if isinstance(date_selection, (tuple, list)):
    selected_date_range = (
        tuple(date_selection)
        if date_selection
        else (minimum_date, maximum_date)
    )
else:
    selected_date_range = (date_selection, date_selection)

analysis_filters = {
    "origin_countries": selected_origins,
    "destination_countries": selected_destinations,
    "carrier_ids": selected_carriers,
    "transport_types": selected_types,
    "vehicle_types": selected_vehicles,
    "distance_range_km": selected_distance_range,
}

try:
    filtered = filter_transport_data(
        orders,
        date_range=selected_date_range,
        **analysis_filters,
    )
    kpis = calculate_kpis(filtered)
    periods = compare_selected_periods(
        orders,
        date_range=selected_date_range,
        filters=analysis_filters,
    )
except (ValueError, TypeError, KeyError) as error:
    st.error(f"Nie można wykonać analizy dla wybranych filtrów: {error}")
    st.stop()

transport_costs = aggregate_cost_by_transport_type(filtered)
cost_share = dict(
    zip(transport_costs["transport_type"], transport_costs["cost_share"])
)
route_costs = aggregate_cost_by_route(filtered)
direction_totals = aggregate_total_cost_by_direction(filtered)
highest_total_route = (
    direction_totals.iloc[0]
    if not direction_totals.empty
    else None
)
highest_unit_rate_route = (
    route_costs.sort_values("weighted_cost_per_km_eur", ascending=False).iloc[0]
    if not route_costs.empty
    else None
)

kpi_columns = st.columns(6)
kpi_columns[0].metric(
    "Łączny koszt",
    format_eur(kpis["total_cost_eur"], app_settings["currency_decimals"]),
)
kpi_columns[1].metric(
    "Średni koszt zlecenia",
    format_eur(kpis["average_cost_eur"], app_settings["currency_decimals"]),
)
kpi_columns[2].metric(
    "Ważony koszt/km",
    format_eur(kpis["average_cost_per_km_eur"], app_settings["rate_decimals"]),
    help="Suma kosztów podzielona przez sumę kilometrów.",
)
kpi_columns[3].metric("Liczba transportów", f"{kpis['transport_count']:,}".replace(",", " "))
kpi_columns[4].metric(
    "Najwyższy koszt łączny kierunku",
    (
        f"{highest_total_route['route']} · "
        f"{format_eur(highest_total_route['route_total_cost_eur'], 0)}"
        if highest_total_route is not None
        else "—"
    ),
)
kpi_columns[5].metric(
    "Udział kosztów FTL / LTL",
    f"{cost_share.get('FTL', 0.0):.1%} / {cost_share.get('LTL', 0.0):.1%}",
)
if highest_unit_rate_route is not None:
    st.caption(
        "Najwyższy ważony koszt/km występuje na kierunku "
        f"{highest_unit_rate_route['route']} ({highest_unit_rate_route['transport_type']}): "
        f"{format_eur(highest_unit_rate_route['weighted_cost_per_km_eur'], app_settings['rate_decimals'])}. "
        "To inny wskaźnik niż najwyższy koszt łączny."
    )

st.subheader("Porównanie z poprzednim okresem")
period_columns = st.columns(4)
period_columns[0].metric(
    "Koszt bieżącego okresu",
    format_eur(periods["current"]["total_cost_eur"], app_settings["currency_decimals"]),
)
period_columns[1].metric(
    "Koszt poprzedniego okresu",
    format_eur(periods["previous"]["total_cost_eur"], app_settings["currency_decimals"]),
)
period_columns[2].metric(
    "Zmiana kosztu łącznego",
    format_eur(periods["total_cost_change_eur"], app_settings["currency_decimals"]),
    (
        f"{periods['total_cost_change_pct']:+.1f}%"
        if periods["total_cost_change_pct"] is not None
        else "brak bazy do porównania"
    ),
)
period_columns[3].metric(
    "Zmiana ważonego kosztu/km",
    (
        f"{periods['weighted_cost_per_km_change_pct']:+.1f}%"
        if periods["weighted_cost_per_km_change_pct"] is not None
        else "brak bazy do porównania"
    ),
)
st.caption(
    f"Bieżący okres: {periods['current_range'][0]} – {periods['current_range'][1]} · "
    f"poprzedni równy okres: {periods['previous_range'][0]} – "
    f"{periods['previous_range'][1]}. Pozostałe filtry pozostają bez zmian."
)

st.subheader("Szczegółowe zestawienia")
if filtered.empty:
    st.warning("Brak transportów spełniających filtry. Zmień zakres lub kryteria.")
else:
    monthly = aggregate_monthly_transport(filtered)
    monthly["month_label"] = pd.to_datetime(monthly["transport_date"]).dt.strftime(
        "%m/%Y"
    )
    monthly_chart = px.line(
        monthly,
        x="month_label",
        y="total_cost_eur",
        markers=True,
        labels={"month_label": "Miesiąc", "total_cost_eur": "Koszt (EUR)"},
        title="Koszty transportu w czasie",
        color_discrete_sequence=[BLUE],
    )

    route_rates = aggregate_weighted_cost_per_km_by_route(filtered)
    route_chart = px.bar(
        route_rates.sort_values("weighted_cost_per_km_eur").tail(15),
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
        title="Ważony koszt/km według kierunku",
        color_discrete_map={"FTL": BLUE, "LTL": ORANGE},
    )

    type_chart = px.bar(
        transport_costs,
        x="transport_type",
        y="total_cost_eur",
        color="transport_type",
        text=transport_costs["cost_share"].map(lambda value: f"{value:.1%}"),
        labels={
            "transport_type": "Rodzaj transportu",
            "total_cost_eur": "Łączny koszt (EUR)",
        },
        title="Łączne koszty FTL i LTL",
        color_discrete_map={"FTL": BLUE, "LTL": GREEN},
    )

    country_data = pd.concat(
        [
            aggregate_cost_by_country(filtered, "origin_country").rename(
                columns={"origin_country": "Kraj", "total_cost_eur": "Koszt (EUR)"}
            ).assign(Rodzaj="Załadunek"),
            aggregate_cost_by_country(filtered, "destination_country").rename(
                columns={
                    "destination_country": "Kraj",
                    "total_cost_eur": "Koszt (EUR)",
                }
            ).assign(Rodzaj="Dostawa"),
        ],
        ignore_index=True,
    )
    country_chart = px.bar(
        country_data,
        x="Kraj",
        y="Koszt (EUR)",
        color="Rodzaj",
        barmode="group",
        title="Koszty według kraju załadunku i dostawy",
        color_discrete_map={"Załadunek": BLUE, "Dostawa": ORANGE},
    )

    distance_costs = aggregate_cost_by_distance_band(filtered)
    distance_chart = px.bar(
        distance_costs,
        x="distance_band",
        y="total_cost_eur",
        labels={
            "distance_band": "Przedział odległości",
            "total_cost_eur": "Łączny koszt (EUR)",
        },
        title="Koszty według przedziałów odległości",
        color_discrete_sequence=[GREEN],
    )
    distribution_chart = px.histogram(
        filtered,
        x="transport_cost_eur",
        nbins=40,
        labels={"transport_cost_eur": "Koszt pojedynczego zlecenia (EUR)"},
        title="Rozkład kosztów pojedynczych zleceń",
        color_discrete_sequence=[ORANGE],
    )

    for chart in (
        monthly_chart,
        route_chart,
        type_chart,
        country_chart,
        distance_chart,
        distribution_chart,
    ):
        chart.update_traces(
            hovertemplate="%{x}<br>Koszt: %{y:,.2f} €<extra></extra>"
        )
    left, right = st.columns(2)
    for column, chart in (
        (left, monthly_chart),
        (right, route_chart),
        (left, type_chart),
        (right, country_chart),
        (left, distance_chart),
        (right, distribution_chart),
    ):
        with column:
            st.plotly_chart(style_figure(chart), width="stretch")

    st.subheader("Kierunki o najwyższych kosztach")
    st.caption(
        "Ranking łącznej wartości wskazuje kierunki o największym wydatku, "
        "a osobny ranking ważonego kosztu/km wskazuje najwyższą stawkę jednostkową."
    )
    direction_columns = st.columns(2)
    direction_columns[0].dataframe(
        direction_totals.nlargest(10, "route_total_cost_eur").loc[
            :,
            [
                "route",
                "route_total_cost_eur",
                "transport_count",
            ],
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "route_total_cost_eur": st.column_config.NumberColumn(
                "Koszt łączny (EUR)",
                format=f"€ %.{app_settings['currency_decimals']}f",
            )
        },
    )
    direction_columns[1].dataframe(
        route_costs.nlargest(10, "weighted_cost_per_km_eur").loc[
            :,
            [
                "route",
                "transport_type",
                "weighted_cost_per_km_eur",
                "transport_count",
            ],
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "weighted_cost_per_km_eur": st.column_config.NumberColumn(
                "Ważony koszt/km (EUR)",
                format=f"€ %.{app_settings['rate_decimals']}f",
            )
        },
    )

    st.subheader("Transporty i odchylenia opisowe")
    average_cost = float(filtered["transport_cost_eur"].mean())
    detail_table = filtered.copy()
    detail_table["deviation_from_mean_eur"] = (
        detail_table["transport_cost_eur"] - average_cost
    )
    detail_table["deviation_from_mean_pct"] = (
        detail_table["deviation_from_mean_eur"] / average_cost
    )
    st.caption(
        "Odchylenie oznacza różnicę względem średniego kosztu zlecenia "
        "w bieżącym filtrowanym zbiorze; nie jest oceną AI ani dowodem "
        "zawyżenia stawki."
    )
    display_columns = (
        "order_id",
        "transport_date",
        "carrier_name",
        "origin_country",
        "destination_country",
        "distance_km",
        "transport_type",
        "vehicle_type",
        "weight_kg",
        "transport_cost_eur",
        "cost_per_km",
        "deviation_from_mean_eur",
        "deviation_from_mean_pct",
    )
    detail_table = detail_table.loc[:, display_columns].rename(
        columns={
            "order_id": "Numer zlecenia",
            "transport_date": "Data",
            "carrier_name": "Przewoźnik",
            "origin_country": "Kraj załadunku",
            "destination_country": "Kraj dostawy",
            "distance_km": "Odległość (km)",
            "transport_type": "Rodzaj transportu",
            "vehicle_type": "Typ pojazdu",
            "weight_kg": "Masa (kg)",
            "transport_cost_eur": "Koszt (EUR)",
            "cost_per_km": "Koszt/km (EUR)",
            "deviation_from_mean_eur": "Odchylenie od średniej (EUR)",
            "deviation_from_mean_pct": "Odchylenie od średniej (%)",
        }
    )
    st.dataframe(
        detail_table.head(app_settings["table_rows"]),
        width="stretch",
        hide_index=True,
        column_config={
            "Data": st.column_config.DateColumn("Data", format="YYYY-MM-DD"),
            "Koszt (EUR)": st.column_config.NumberColumn(
                "Koszt (EUR)", format=f"€ %.{app_settings['currency_decimals']}f"
            ),
            "Koszt/km (EUR)": st.column_config.NumberColumn(
                "Koszt/km (EUR)", format=f"€ %.{app_settings['rate_decimals']}f"
            ),
            "Odchylenie od średniej (EUR)": st.column_config.NumberColumn(
                "Odchylenie od średniej (EUR)",
                format=f"€ %.{app_settings['currency_decimals']}f",
            ),
            "Odchylenie od średniej (%)": st.column_config.NumberColumn(
                "Odchylenie od średniej (%)", format="%.2f%%"
            ),
        },
    )

st.caption(
    "Dane są syntetyczne. Koszt/km jest ważony jako suma kosztów / suma "
    "kilometrów; wszystkie wartości mają charakter demonstracyjny."
)
