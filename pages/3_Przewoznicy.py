from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.transport_analyzer.analytics.carrier_analysis import (
    analyze_rate_deviations,
    calculate_comparable_statistics,
    create_comparison_groups,
    estimate_potential_savings,
    rank_carriers,
)
from src.transport_analyzer.analytics.filters import filter_transport_data
from src.transport_analyzer.data.repository import (
    DEFAULT_DATA_PATH,
    load_transport_data,
)
from src.transport_analyzer.data.schemas import VEHICLE_SPECIFICATIONS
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
    page_title="Przewoźnicy | AI Transport Cost Analyzer",
    page_icon="🚚",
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

try:
    app_settings = get_session_settings(st.session_state)
except ValueError as error:
    st.error(f"Ustawienia aplikacji są nieprawidłowe: {error}")
    st.stop()
default_filters = default_filter_values(app_settings)


def format_eur(value: float | int | None, decimals: int = 2) -> str:
    if value is None or pd.isna(value):
        return "—"
    whole, _, fractional = f"{value:,.{decimals}f}".partition(".")
    decimal_part = f",{fractional}" if decimals else ""
    return f"{whole.replace(',', ' ')}{decimal_part} €"


def style_figure(figure, height: int = 380):
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor=BACKGROUND_COLOR,
        plot_bgcolor=PANEL_COLOR,
        font_color=TEXT_COLOR,
        height=height,
        margin={"l": 16, "r": 16, "t": 48, "b": 16},
        legend_title_text="",
    )
    figure.update_xaxes(gridcolor="rgba(148, 163, 184, 0.14)")
    figure.update_yaxes(gridcolor="rgba(148, 163, 184, 0.14)")
    return figure


st.title("Analiza i porównywanie przewoźników")
st.caption(
    "Porównania obejmują wyłącznie grupy zbliżonych zleceń; "
    "wyniki nie są gwarancją przyszłej ceny ani dostępności przewoźnika."
)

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

if orders.empty:
    st.warning("Brak danych transportowych do analizy.")
    st.stop()

dates = pd.to_datetime(orders["transport_date"])
minimum_date = dates.min().date()
maximum_date = dates.max().date()
minimum_distance = int(orders["distance_km"].min())
maximum_distance = int(orders["distance_km"].max())
country_options = sorted(
    set(orders["origin_country"]) | set(orders["destination_country"])
)
vehicle_options = sorted(orders["vehicle_type"].unique())
carrier_options = (
    orders[["carrier_id", "carrier_name"]]
    .drop_duplicates()
    .sort_values("carrier_name")
)
carrier_labels = dict(
    zip(carrier_options["carrier_id"], carrier_options["carrier_name"])
)

with st.sidebar:
    st.header("Filtry porównania")
    st.caption("Wszystkie kryteria są stosowane łącznie.")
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
    selected_distance_range = st.slider(
        "Zakres odległości (km)",
        min_value=minimum_distance,
        max_value=maximum_distance,
        value=(minimum_distance, maximum_distance),
    )
    selected_carriers = st.multiselect(
        "Przewoźnicy do porównania",
        options=carrier_options["carrier_id"].tolist(),
        default=carrier_options["carrier_id"].tolist(),
        format_func=lambda carrier_id: (
            f"{carrier_labels[carrier_id]} ({carrier_id})"
        ),
    )
    include_anomalies = st.checkbox(
        "Uwzględnij oznaczone anomalie",
        value=False,
        help=(
            "Anomalie są kontrolowanymi oznaczeniami generatora, "
            "a nie wynikiem modelu AI. Domyślnie są wykluczone."
        ),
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
        vehicle_types=selected_vehicles,
        distance_range_km=selected_distance_range,
    )
    comparison_groups = create_comparison_groups(
        filtered_orders,
        include_anomalies=include_anomalies,
        min_group_observations=app_settings["min_group_observations"],
        min_group_carriers=app_settings["min_group_carriers"],
    )
    comparable_statistics = calculate_comparable_statistics(comparison_groups)
    savings = estimate_potential_savings(comparison_groups)
except (OSError, ValueError, TypeError, KeyError) as error:
    st.error(f"Nie można wykonać analizy przewoźników: {error}")
    st.stop()

comparable_orders = comparison_groups.loc[comparison_groups["is_comparable"]]
comparable_group_count = comparable_orders["comparison_group"].nunique()
reliable_carrier_count = (
    int(
        rank_carriers(
            comparison_groups,
            comparable_statistics,
            min_orders_per_carrier=app_settings["min_orders_per_carrier"],
            min_comparable_groups=app_settings["min_groups_per_carrier"],
        )["is_reliable"].sum()
    )
    if not comparison_groups.empty
    else 0
)
excluded_anomaly_count = (
    int(filtered_orders["is_anomaly"].sum()) if not include_anomalies else 0
)
potential_savings_total = float(savings["potential_savings_eur"].sum())

summary_columns = st.columns(4)
summary_columns[0].metric(
    "Zlecenia po filtrach",
    f"{len(filtered_orders):,}".replace(",", " "),
)
summary_columns[1].metric(
    "Zlecenia porównywalne",
    f"{int(comparable_orders.shape[0]):,}".replace(",", " "),
)
summary_columns[2].metric("Grupy porównawcze", str(comparable_group_count))
summary_columns[3].metric(
    "Potencjalne oszczędności",
    format_eur(potential_savings_total, app_settings["currency_decimals"]),
    help="Suma dotyczy wyłącznie zleceń w kwalifikujących się grupach.",
)

anomaly_message = (
    f"Uwzględniono {int(filtered_orders['is_anomaly'].sum())} oznaczonych "
    "anomalii syntetycznych."
    if include_anomalies
    else f"Wykluczono {excluded_anomaly_count} oznaczonych anomalii syntetycznych."
)
st.caption(
    anomaly_message
    + " Oznaczenie pochodzi z generatora i nie jest detekcją AI."
)

if filtered_orders.empty:
    st.warning("Brak zleceń spełniających wybrane filtry.")
elif comparable_orders.empty:
    st.warning(
        "Po filtrach nie ma grup spełniających próg porównywalności: co najmniej "
        f"{app_settings['min_group_observations']} zleceń i "
        f"{app_settings['min_group_carriers']} przewoźników "
        "dla wspólnego kierunku, rodzaju transportu, pojazdu, przedziału "
        "odległości, wykorzystania ładowności i roku. Ranking oraz oszczędności "
        "nie są wyliczane dla takich zleceń."
    )
elif not comparable_orders.empty and reliable_carrier_count == 0:
    st.warning(
        "Istnieją grupy porównawcze, ale żaden przewoźnik nie ma co najmniej "
        f"{app_settings['min_orders_per_carrier']} zleceń w "
        f"{app_settings['min_groups_per_carrier']} grupach. Pozycje rankingu pozostają "
        "niewyznaczone."
    )
elif reliable_carrier_count < int(comparison_groups["carrier_id"].nunique()):
    st.warning(
        "Część przewoźników ma zbyt mało porównywalnych obserwacji. "
        "Pozycje otrzymują wyłącznie przewoźnicy spełniający próg wiarygodności."
    )

with st.expander("Metoda porównywania i progi wiarygodności"):
    st.markdown(
        f"""
        Kohorta wymaga tego samego **kierunku kraj-kraj**, rodzaju FTL/LTL,
        typu pojazdu i roku realizacji. Odległość jest grupowana w przedziały
        0–249, 250–499, 500–999, 1000–1999 i 2000+ km. Masa jest porównywana
        jako wykorzystanie ładowności pojazdu (do 50% albo powyżej 50%).
        Zastosowany zakres dat dodatkowo ogranicza analizę.

        Grupa jest porównywalna przy minimum {app_settings["min_group_observations"]}
        zleceniach i {app_settings["min_group_carriers"]} przewoźnikach. Pozycja rankingu
        wymaga od przewoźnika minimum {app_settings["min_orders_per_carrier"]}
        porównywalnych zleceń w {app_settings["min_groups_per_carrier"]} grupach.
        Grupy niespełniające progów nie wchodzą do rankingu ani szacowania
        oszczędności.
        """
    )

ranking_sort_labels = {
    "Odchylenie ważonego kosztu/km od peerów (%)": (
        "weighted_cost_per_km_deviation_pct"
    ),
    "Odchylenie mediany kosztu od peerów (%)": "median_deviation_pct",
    "Liczba porównywalnych zleceń": "comparable_order_count",
}

ranking, rate_tab, savings_tab = st.tabs(
    ["Ranking", "Porównanie stawek", "Potencjalne oszczędności"]
)

with ranking:
    sort_label = st.selectbox(
        "Sortuj ranking według",
        options=list(ranking_sort_labels),
        index=0,
    )
    sort_order = st.selectbox(
        "Kolejność",
        options=("Rosnąco", "Malejąco"),
        help="Dla kosztów rosnąco oznacza niższą wartość na początku.",
    )
    carrier_ranking = rank_carriers(
        comparison_groups,
        comparable_statistics,
        sort_by=ranking_sort_labels[sort_label],
        ascending=sort_order == "Rosnąco",
        min_orders_per_carrier=app_settings["min_orders_per_carrier"],
        min_comparable_groups=app_settings["min_groups_per_carrier"],
    )

    reliable_ranking = carrier_ranking.loc[carrier_ranking["is_reliable"]]
    if reliable_ranking.empty:
        st.info(
            "Brak przewoźników spełniających próg rankingu. "
            "Poniższa tabela pokazuje dostępność próby, a nie pozycje."
        )
    else:
        st.caption(
            "Pozycja jest wyznaczana tylko dla przewoźników z co najmniej "
            f"{app_settings['min_orders_per_carrier']} porównywalnymi zleceniami "
            f"w {app_settings['min_groups_per_carrier']} grupach. Koszt/km w rankingu "
            "to odchylenie od stawek peerów w tych samych grupach, a nie "
            "niekorygowana średnia między różnymi trasami."
        )
        weighted_ranking = reliable_ranking.sort_values(
            "weighted_cost_per_km_deviation_pct"
        )
        ranking_chart = px.bar(
            weighted_ranking,
            x="weighted_cost_per_km_deviation_pct",
            y="carrier_name",
            orientation="h",
            color="weighted_cost_per_km_deviation_pct",
            color_continuous_scale=[GREEN, ORANGE, RED],
            color_continuous_midpoint=0,
            labels={
                "carrier_name": "Przewoźnik",
                "weighted_cost_per_km_deviation_pct": (
                    "Odchylenie ważonego kosztu/km od peerów (%)"
                ),
            },
            title="Ranking wg ważonego kosztu/km w porównywalnych grupach",
            custom_data=[
                "comparable_order_count",
                "comparable_group_count",
                "weighted_cost_per_km_eur",
            ],
        )
        ranking_chart.add_vline(x=0, line_dash="dash", line_color=TEXT_COLOR)
        ranking_chart.update_traces(
            hovertemplate=(
                "%{y}<br>Odchylenie od peerów: %{x:+.1f}%"
                "<br>Ważony koszt/km (EUR): %{customdata[2]:,.4f}"
                "<br>Porównywalne zlecenia: %{customdata[0]}"
                "<br>Grupy: %{customdata[1]}<extra></extra>"
            )
        )
        st.plotly_chart(style_figure(ranking_chart, height=520), width="stretch")

    ranking_table = carrier_ranking.rename(
        columns={
            "rank_position": "Pozycja",
            "carrier_id": "ID przewoźnika",
            "carrier_name": "Przewoźnik",
            "comparable_order_count": "Porównywalne zlecenia",
            "comparable_group_count": "Grupy porównawcze",
            "total_cost_eur": "Łączny koszt porównywalnych (EUR)",
            "average_cost_eur": "Średni koszt (EUR)",
            "median_cost_eur": "Mediana kosztu (EUR)",
            "weighted_cost_per_km_eur": "Ważony koszt/km (EUR)",
            "minimum_cost_eur": "Min. koszt (EUR)",
            "maximum_cost_eur": "Maks. koszt (EUR)",
            "included_synthetic_anomaly_count": "Uwzględnione anomalie",
            "median_deviation_pct": "Odchylenie mediany (%)",
            "weighted_cost_per_km_deviation_pct": "Odchylenie kosztu/km (%)",
            "is_reliable": "Próg wiarygodności",
        }
    )
    ranking_table["Próg wiarygodności"] = ranking_table[
        "Próg wiarygodności"
    ].map({True: "Spełniony", False: "Za mało danych"})
    st.dataframe(
        ranking_table.head(app_settings["table_rows"]),
        width="stretch",
        hide_index=True,
        column_config={
            "Pozycja": st.column_config.NumberColumn("Pozycja", format="%d"),
            "Łączny koszt porównywalnych (EUR)": st.column_config.NumberColumn(
                "Łączny koszt porównywalnych (EUR)",
                format=f"€ %.{app_settings['currency_decimals']}f",
            ),
            "Średni koszt (EUR)": st.column_config.NumberColumn(
                "Średni koszt (EUR)",
                format=f"€ %.{app_settings['currency_decimals']}f",
            ),
            "Mediana kosztu (EUR)": st.column_config.NumberColumn(
                "Mediana kosztu (EUR)",
                format=f"€ %.{app_settings['currency_decimals']}f",
            ),
            "Ważony koszt/km (EUR)": st.column_config.NumberColumn(
                "Ważony koszt/km (EUR)",
                format=f"€ %.{app_settings['rate_decimals']}f",
            ),
            "Min. koszt (EUR)": st.column_config.NumberColumn(
                "Min. koszt (EUR)",
                format=f"€ %.{app_settings['currency_decimals']}f",
            ),
            "Maks. koszt (EUR)": st.column_config.NumberColumn(
                "Maks. koszt (EUR)",
                format=f"€ %.{app_settings['currency_decimals']}f",
            ),
            "Odchylenie mediany (%)": st.column_config.NumberColumn(
                "Odchylenie mediany (%)", format="%.1f%%"
            ),
            "Odchylenie kosztu/km (%)": st.column_config.NumberColumn(
                "Odchylenie kosztu/km (%)", format="%.1f%%"
            ),
        },
    )

with rate_tab:
    if comparable_statistics.empty:
        st.info("Brak wystarczających grup do porównania stawek.")
    else:
        group_options = (
            comparable_statistics.drop_duplicates("comparison_group")
            .sort_values("group_order_count", ascending=False)
            .reset_index(drop=True)
        )
        group_labels = {
            row.comparison_group: (
                f"{row.origin_country} → {row.destination_country} · "
                f"{row.transport_type} · {row.vehicle_type} · "
                f"{row.distance_band} · {row.load_utilization_band} · "
                f"{row.period_year} ({row.group_order_count} zleceń)"
            )
            for row in group_options.itertuples(index=False)
        }
        selected_group = st.selectbox(
            "Porównywalna grupa transportów",
            options=group_options["comparison_group"].tolist(),
            format_func=lambda group_id: group_labels[group_id],
        )
        group_statistics = comparable_statistics.loc[
            comparable_statistics["comparison_group"] == selected_group
        ].sort_values("median_cost_eur")
        group_orders = comparable_orders.loc[
            comparable_orders["comparison_group"] == selected_group
        ]

        median_cost_chart = px.bar(
            group_statistics,
            x="carrier_name",
            y="median_cost_eur",
            color_discrete_sequence=[BLUE],
            labels={
                "carrier_name": "Przewoźnik",
                "median_cost_eur": "Mediana kosztu zlecenia (EUR)",
            },
            title="Mediana kosztu zlecenia w wybranej grupie",
            custom_data=["observation_count", "reference_median_cost_eur"],
        )
        reference_median = float(group_statistics["median_cost_eur"].median())
        median_cost_chart.add_hline(
            y=reference_median,
            line_dash="dash",
            line_color=ORANGE,
            annotation_text="Mediana median przewoźników",
        )
        median_cost_chart.update_traces(
            hovertemplate=(
                "%{x}<br>Mediana kosztu: %{y:,.2f} €"
                "<br>Zlecenia: %{customdata[0]}"
                "<br>Mediana pozostałych przewoźników: %{customdata[1]:,.2f} €"
                "<extra></extra>"
            )
        )

        deviation_statistics = analyze_rate_deviations(group_statistics)
        deviation_chart = px.bar(
            deviation_statistics.sort_values("median_deviation_pct"),
            x="median_deviation_pct",
            y="carrier_name",
            orientation="h",
            color="median_deviation_pct",
            color_continuous_scale=[GREEN, ORANGE, RED],
            color_continuous_midpoint=0,
            labels={
                "carrier_name": "Przewoźnik",
                "median_deviation_pct": "Odchylenie od mediany peerów (%)",
            },
            title="Odchylenie mediany kosztu od pozostałych przewoźników",
        )
        deviation_chart.add_vline(x=0, line_dash="dash", line_color=TEXT_COLOR)
        deviation_chart.update_traces(
            hovertemplate="%{y}<br>Odchylenie: %{x:+.1f}%<extra></extra>"
        )

        left, right = st.columns(2)
        with left:
            st.plotly_chart(style_figure(median_cost_chart), width="stretch")
        with right:
            st.plotly_chart(style_figure(deviation_chart), width="stretch")

        distribution_chart = px.box(
            group_orders,
            x="carrier_name",
            y="transport_cost_eur",
            color="carrier_name",
            points="all",
            labels={
                "carrier_name": "Przewoźnik",
                "transport_cost_eur": "Koszt zlecenia (EUR)",
            },
            title="Rozkład kosztów zleceń w wybranej grupie",
            custom_data=["order_id", "is_anomaly"],
        )
        distribution_chart.update_traces(
            hovertemplate=(
                "%{x}<br>Koszt: %{y:,.2f} €"
                "<br>Zlecenie: %{customdata[0]}"
                "<br>Anomalia syntetyczna: %{customdata[1]}<extra></extra>"
            )
        )
        st.plotly_chart(style_figure(distribution_chart, height=440), width="stretch")

        detail_columns = (
            "carrier_name",
            "observation_count",
            "total_cost_eur",
            "median_cost_eur",
            "average_cost_eur",
            "weighted_cost_per_km_eur",
            "minimum_cost_eur",
            "maximum_cost_eur",
            "reference_median_cost_eur",
            "median_deviation_pct",
            "reference_weighted_cost_per_km_eur",
            "weighted_cost_per_km_deviation_pct",
            "synthetic_anomaly_count",
        )
        detail_labels = {
            "carrier_name": "Przewoźnik",
            "observation_count": "Liczba obserwacji",
            "total_cost_eur": "Łączny koszt (EUR)",
            "median_cost_eur": "Mediana kosztu (EUR)",
            "average_cost_eur": "Średni koszt (EUR)",
            "weighted_cost_per_km_eur": "Ważony koszt/km (EUR)",
            "minimum_cost_eur": "Min. koszt (EUR)",
            "maximum_cost_eur": "Maks. koszt (EUR)",
            "reference_median_cost_eur": "Mediana peerów (EUR)",
            "median_deviation_pct": "Odchylenie mediany (%)",
            "reference_weighted_cost_per_km_eur": "Koszt/km peerów (EUR)",
            "weighted_cost_per_km_deviation_pct": "Odchylenie kosztu/km (%)",
            "synthetic_anomaly_count": "Anomalie syntetyczne",
        }
        detail_table = group_statistics.loc[:, detail_columns].rename(
            columns=detail_labels
        )
        st.subheader("Statystyki wybranej grupy")
        st.dataframe(
            detail_table.head(app_settings["table_rows"]),
            width="stretch",
            hide_index=True,
            column_config={
                label: st.column_config.NumberColumn(
                    label, format=f"€ %.{app_settings['currency_decimals']}f"
                )
                for label in (
                    "Łączny koszt (EUR)",
                    "Mediana kosztu (EUR)",
                    "Średni koszt (EUR)",
                    "Min. koszt (EUR)",
                    "Maks. koszt (EUR)",
                    "Mediana peerów (EUR)",
                )
            }
            | {
                "Ważony koszt/km (EUR)": st.column_config.NumberColumn(
                    "Ważony koszt/km (EUR)",
                    format=f"€ %.{app_settings['rate_decimals']}f",
                ),
                "Koszt/km peerów (EUR)": st.column_config.NumberColumn(
                    "Koszt/km peerów (EUR)",
                    format=f"€ %.{app_settings['rate_decimals']}f",
                ),
                "Odchylenie mediany (%)": st.column_config.NumberColumn(
                    "Odchylenie mediany (%)", format="%.1f%%"
                ),
                "Odchylenie kosztu/km (%)": st.column_config.NumberColumn(
                    "Odchylenie kosztu/km (%)", format="%.1f%%"
                ),
            },
        )

with savings_tab:
    st.caption(
        "Referencją jest mediana historycznych kosztów porównywalnych zleceń "
        "pozostałych przewoźników w tej samej grupie. Potencjalna oszczędność "
        "nie oznacza dostępności ani gwarantowanej oferty."
    )
    positive_savings = savings.loc[savings["potential_savings_eur"] > 0].copy()
    if positive_savings.empty:
        st.info(
            "Brak dodatnich potencjalnych oszczędności w porównywalnych grupach."
        )
    else:
        savings_by_carrier = (
            positive_savings.groupby(["carrier_id", "carrier_name"], as_index=False)
            .agg(
                potential_savings_eur=("potential_savings_eur", "sum"),
                opportunity_count=("order_id", "count"),
                included_synthetic_anomaly_count=("is_anomaly", "sum"),
            )
            .sort_values("potential_savings_eur", ascending=True)
        )
        savings_chart = px.bar(
            savings_by_carrier,
            x="potential_savings_eur",
            y="carrier_name",
            orientation="h",
            color_discrete_sequence=[GREEN],
            labels={
                "carrier_name": "Przewoźnik",
                "potential_savings_eur": "Potencjalna różnica (EUR)",
            },
            title="Potencjalna różnica względem median peerów",
            custom_data=["opportunity_count", "included_synthetic_anomaly_count"],
        )
        savings_chart.update_traces(
            hovertemplate=(
                "%{y}<br>Potencjalna różnica: %{x:,.2f} €"
                "<br>Zlecenia: %{customdata[0]}"
                "<br>Oznaczone anomalie: %{customdata[1]}<extra></extra>"
            )
        )
        st.plotly_chart(style_figure(savings_chart, height=520), width="stretch")

        savings_columns = (
            "order_id",
            "carrier_name",
            "origin_country",
            "destination_country",
            "transport_type",
            "vehicle_type",
            "distance_band",
            "load_utilization_band",
            "period_year",
            "transport_cost_eur",
            "reference_cost_eur",
            "potential_savings_eur",
            "potential_savings_pct",
            "peer_carrier_count",
            "group_order_count",
            "is_anomaly",
        )
        savings_labels = {
            "order_id": "Numer zlecenia",
            "carrier_name": "Przewoźnik",
            "origin_country": "Kraj załadunku",
            "destination_country": "Kraj dostawy",
            "transport_type": "Rodzaj transportu",
            "vehicle_type": "Typ pojazdu",
            "distance_band": "Przedział odległości",
            "load_utilization_band": "Wykorzystanie ładowności",
            "period_year": "Rok",
            "transport_cost_eur": "Koszt zlecenia (EUR)",
            "reference_cost_eur": "Koszt referencyjny (EUR)",
            "potential_savings_eur": "Potencjalna różnica (EUR)",
            "potential_savings_pct": "Potencjalna różnica (%)",
            "peer_carrier_count": "Przewoźnicy porównawczy",
            "group_order_count": "Zlecenia w grupie",
            "is_anomaly": "Anomalia syntetyczna",
        }
        savings_table = positive_savings.loc[:, savings_columns].rename(
            columns=savings_labels
        )
        st.subheader("Porównywalne zlecenia z dodatnią różnicą")
        st.dataframe(
            savings_table.head(app_settings["table_rows"]),
            width="stretch",
            height=420,
            hide_index=True,
            column_config={
                label: st.column_config.NumberColumn(
                    label, format=f"€ %.{app_settings['currency_decimals']}f"
                )
                for label in (
                    "Koszt zlecenia (EUR)",
                    "Koszt referencyjny (EUR)",
                    "Potencjalna różnica (EUR)",
                )
            }
            | {
                "Potencjalna różnica (%)": st.column_config.NumberColumn(
                    "Potencjalna różnica (%)", format="%.1f%%"
                ),
                "Anomalia syntetyczna": st.column_config.CheckboxColumn(
                    "Anomalia syntetyczna"
                ),
            },
        )
