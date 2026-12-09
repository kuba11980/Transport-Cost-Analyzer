from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import streamlit as st

from src.transport_analyzer.analytics.carrier_analysis import (
    calculate_comparable_statistics,
    create_comparison_groups,
    rank_carriers,
)
from src.transport_analyzer.data.repository import (
    DEFAULT_DATA_PATH,
    load_transport_data,
)
from src.transport_analyzer.data.schemas import (
    COUNTRY_CITIES,
    VEHICLE_SPECIFICATIONS,
)
from src.transport_analyzer.ml.forecasting import (
    chronological_split,
    dataset_fingerprint,
    load_or_train_model,
)
from src.transport_analyzer.services.simulation import (
    compare_offer,
    get_carrier_reference_cost,
    simulate_transport,
)
from src.transport_analyzer.services.settings import get_session_settings


BACKGROUND_COLOR = "#0F172A"
PANEL_COLOR = "#1E293B"
BLUE = "#3B82F6"
GREEN = "#22C55E"
ORANGE = "#F59E0B"
RED = "#EF4444"
TEXT_COLOR = "#F8FAFC"

st.set_page_config(
    page_title="Symulator | AI Transport Cost Analyzer",
    page_icon="🧮",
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


def format_eur(value: float, decimals: int = 2) -> str:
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


def choose_default_order(
    orders: pd.DataFrame,
    test_start_date: pd.Timestamp,
    app_settings: dict,
) -> pd.Series:
    dated_orders = orders.copy()
    dated_orders["transport_date"] = pd.to_datetime(
        dated_orders["transport_date"], errors="coerce"
    )
    history = dated_orders.loc[
        dated_orders["transport_date"] < test_start_date
    ].copy()
    grouped = create_comparison_groups(
        history,
        include_anomalies=False,
        min_group_observations=app_settings["min_group_observations"],
        min_group_carriers=app_settings["min_group_carriers"],
    )
    eligible = grouped.loc[grouped["is_comparable"]]
    if not eligible.empty:
        statistics = calculate_comparable_statistics(eligible)
        ranking = rank_carriers(
            grouped,
            statistics,
            min_orders_per_carrier=app_settings["min_orders_per_carrier"],
            min_comparable_groups=app_settings["min_groups_per_carrier"],
        )
        reliable_carriers = set(
            ranking.loc[ranking["is_reliable"], "carrier_id"]
        )
        reliable = statistics.loc[
            statistics["carrier_id"].isin(reliable_carriers)
        ]
        if not reliable.empty:
            group_support = (
                reliable.groupby("comparison_group", as_index=False)
                .agg(
                    reliable_carriers=("carrier_id", "nunique"),
                    order_count=("group_order_count", "first"),
                )
                .sort_values(
                    ["reliable_carriers", "order_count"],
                    ascending=False,
                    kind="mergesort",
                )
            )
            chosen_group = group_support.iloc[0]["comparison_group"]
            return eligible.loc[
                eligible["comparison_group"] == chosen_group
            ].iloc[0]
    if history.empty:
        raise ValueError("Brak historycznych danych do przygotowania symulatora.")
    return history.iloc[0]


@st.cache_resource(show_spinner=False)
def load_forecast_evaluation(
    fingerprint: str,
    _orders: pd.DataFrame,
) -> dict:
    return load_or_train_model(_orders)


def input_signature(values: dict, settings: dict) -> tuple:
    input_values = tuple(
        str(values[field])
        for field in (
            "origin_country",
            "origin_city",
            "destination_country",
            "destination_city",
            "distance_km",
            "transport_type",
            "vehicle_type",
            "weight_kg",
            "transport_date",
        )
    )
    setting_values = tuple(
        settings[key]
        for key in (
            "min_group_observations",
            "min_group_carriers",
            "min_orders_per_carrier",
            "warning_threshold_pct",
            "high_threshold_pct",
        )
    )
    return input_values + setting_values


st.title("Symulator kosztów transportu")
st.caption(
    "Prognoza Random Forest, porównanie historyczne przewoźników i ocena "
    "otrzymanej oferty · wyłącznie dane syntetyczne"
)

csv_was_missing = not DEFAULT_DATA_PATH.is_file()
try:
    orders = load_transport_data()
    if orders.empty:
        st.error("Brak zleceń do przeprowadzenia symulacji.")
        st.stop()
    current_fingerprint = dataset_fingerprint(orders)
    with st.spinner("Wczytywanie modelu prognozującego..."):
        evaluation = load_forecast_evaluation(current_fingerprint, orders)
    split = chronological_split(orders)
    default_order = choose_default_order(
        orders,
        split.test_start_date,
        app_settings,
    )
except (OSError, ValueError, TypeError, KeyError, EOFError, ImportError) as error:
    st.error(f"Nie można przygotować symulatora: {error}")
    st.stop()

if csv_was_missing:
    st.info("Nie znaleziono CSV. Utworzono nowy syntetyczny zestaw zleceń.")

st.info(
    "Odległość jest wprowadzana ręcznie i nie oznacza wyznaczenia trasy. "
    "Prognoza bazowa nie uwzględnia konkretnego przewoźnika. Historia rankingu "
    "kończy się przed niezależnym testem modelu i pomija anomalie generatora."
)

left_column, right_column = st.columns([1, 1.25], gap="large")

with left_column:
    st.subheader("Parametry transportu")
    countries = sorted(COUNTRY_CITIES)
    origin_default = str(default_order["origin_country"])
    destination_default = str(default_order["destination_country"])
    origin_country = st.selectbox(
        "Kraj załadunku",
        countries,
        index=countries.index(origin_default),
        key="simulation_origin_country",
    )
    origin_cities = sorted(COUNTRY_CITIES[origin_country])
    origin_city = st.selectbox(
        "Miejscowość załadunku",
        origin_cities,
        index=(
            origin_cities.index(default_order["origin_city"])
            if default_order["origin_city"] in origin_cities
            else 0
        ),
        key="simulation_origin_city",
    )
    destination_country = st.selectbox(
        "Kraj dostawy",
        countries,
        index=countries.index(destination_default),
        key="simulation_destination_country",
    )
    destination_cities = sorted(COUNTRY_CITIES[destination_country])
    destination_city = st.selectbox(
        "Miejscowość dostawy",
        destination_cities,
        index=(
            destination_cities.index(default_order["destination_city"])
            if default_order["destination_city"] in destination_cities
            else 0
        ),
        key="simulation_destination_city",
    )

    transport_types = ("FTL", "LTL")
    default_transport_type = str(default_order["transport_type"])
    transport_type = st.selectbox(
        "Rodzaj transportu",
        transport_types,
        index=transport_types.index(default_transport_type),
        key="simulation_transport_type",
    )
    vehicles = [
        vehicle
        for vehicle, specification in VEHICLE_SPECIFICATIONS.items()
        if specification[0] == transport_type
    ]
    default_vehicle = str(default_order["vehicle_type"])
    vehicle_type = st.selectbox(
        "Typ pojazdu",
        vehicles,
        index=vehicles.index(default_vehicle) if default_vehicle in vehicles else 0,
        key="simulation_vehicle_type",
    )
    _, vehicle_capacity, minimum_weight = VEHICLE_SPECIFICATIONS[vehicle_type]
    default_weight = int(default_order["weight_kg"])
    weight_kg = st.number_input(
        "Masa ładunku (kg)",
        min_value=minimum_weight,
        max_value=vehicle_capacity,
        value=min(max(default_weight, minimum_weight), vehicle_capacity),
        step=100,
        key="simulation_weight",
    )
    distance_km = st.number_input(
        "Odległość (km) — wprowadź ręcznie",
        min_value=1,
        max_value=20_000,
        value=min(max(int(default_order["distance_km"]), 1), 20_000),
        step=25,
        key="simulation_distance",
    )
    transport_date = st.date_input(
        "Planowana data transportu",
        value=pd.Timestamp(default_order["transport_date"]).date(),
        key="simulation_date",
    )

    simulation_values = {
        "origin_country": origin_country,
        "origin_city": origin_city,
        "destination_country": destination_country,
        "destination_city": destination_city,
        "distance_km": distance_km,
        "transport_type": transport_type,
        "vehicle_type": vehicle_type,
        "weight_kg": weight_kg,
        "transport_date": pd.Timestamp(transport_date),
    }
    current_signature = input_signature(simulation_values, app_settings)
    if st.button(
        "Prognozuj koszt i porównaj przewoźników",
        type="primary",
        use_container_width=True,
    ):
        try:
            st.session_state["simulation_result"] = simulate_transport(
                orders,
                evaluation,
                simulation_values,
                min_group_observations=app_settings["min_group_observations"],
                min_group_carriers=app_settings["min_group_carriers"],
                min_orders_per_carrier=app_settings["min_orders_per_carrier"],
                min_comparable_groups=1,
            )
            st.session_state["simulation_signature"] = current_signature
            st.session_state.pop("simulation_offer_result", None)
            st.session_state.pop("simulation_offer_signature", None)
        except (ValueError, TypeError, KeyError) as error:
            st.error(f"Nie można wykonać symulacji: {error}")

with right_column:
    st.subheader("Prognoza i rekomendacje")
    result = st.session_state.get("simulation_result")
    result_is_current = (
        result is not None
        and st.session_state.get("simulation_signature") == current_signature
    )
    if not result_is_current:
        if result is not None:
            st.warning(
                "Parametry transportu zostały zmienione. Uruchom symulację "
                "ponownie, aby odświeżyć wyniki."
            )
        else:
            st.info("Uzupełnij parametry po lewej i uruchom symulację.")
    else:
        metric_columns = st.columns(3)
        metric_columns[0].metric(
            "Prognoza AI",
            format_eur(
                result["predicted_cost_eur"],
                app_settings["currency_decimals"],
            ),
        )
        metric_columns[1].metric(
            "Prognoza AI / km",
            format_eur(result["predicted_cost_per_km_eur"], app_settings["rate_decimals"]),
        )
        metric_columns[2].metric(
            "Orientacyjny zakres",
            (
                f"{format_eur(result['interval_lower_eur'], app_settings['currency_decimals'])} – "
                f"{format_eur(result['interval_upper_eur'], app_settings['currency_decimals'])}"
            ),
        )
        st.caption(
            "Zakres kosztowy opiera się na percentylach błędów modelu "
            "z testu; nie jest formalnym ani skalibrowanym przedziałem ufności."
        )

        coverage = result["coverage"]
        if coverage["is_sufficient"]:
            st.success(coverage["message"])
        else:
            st.warning(coverage["message"])

        prediction_coverage = result["prediction_coverage"]
        if prediction_coverage["is_out_of_range"]:
            st.warning(
                "Uwaga: parametry transportu wykraczają poza zakres danych "
                "wykorzystanych do trenowania modelu. Prognoza może być mniej "
                "wiarygodna. Poza zakresem: "
                + ", ".join(prediction_coverage["out_of_range_features"])
                + "."
            )
        if prediction_coverage["has_unrepresented_categories"]:
            st.warning(
                "Brak reprezentacji w treningu dla kategorii/kierunku: "
                + ", ".join(prediction_coverage["unrepresented_categories"])
                + ". Kodowanie kategorii nie gwarantuje wiarygodnej prognozy."
            )
        if prediction_coverage["has_few_similar_observations"]:
            st.warning(
                "Mała liczba podobnych obserwacji w danych treningowych: "
                f"{prediction_coverage['similar_observation_count']} "
                f"(wymagane co najmniej "
                f"{prediction_coverage['minimum_similar_observations']})."
            )
        st.caption(
            "Zakresy i podobieństwo są liczone z części treningowej bez "
            "syntetycznych anomalii. Ostrzeżenia nie są miarą pewności "
            "matematycznej ani oceną jakości dla pojedynczego zlecenia."
        )

        interval_figure = go.Figure(
            go.Scatter(
                x=[result["predicted_cost_eur"]],
                y=["Prognoza AI"],
                mode="markers",
                marker={"color": BLUE, "size": 14},
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [
                        result["interval_upper_eur"]
                        - result["predicted_cost_eur"]
                    ],
                    "arrayminus": [
                        result["predicted_cost_eur"]
                        - result["interval_lower_eur"]
                    ],
                    "color": ORANGE,
                    "thickness": 3,
                    "width": 10,
                },
                name="Koszt orientacyjny",
            )
        )
        interval_figure.update_layout(
            title="Prognozowany koszt i orientacyjny zakres",
            xaxis_title="Koszt (EUR)",
            showlegend=False,
        )
        st.plotly_chart(
            style_figure(interval_figure, height=230),
            width="stretch",
        )

        ranking = result["carrier_ranking"]
        st.subheader("Ranking dla konkretnej symulacji")
        st.caption(
            "To ranking historycznych przewoźników dla parametrów bieżącego "
            "transportu, a nie ranking ogólny przewoźników."
        )
        rank_metrics = st.columns(4)
        rank_metrics[0].metric("Porównywalne zlecenia", coverage["similar_order_count"])
        rank_metrics[1].metric("Przewoźnicy w grupie", coverage["similar_carrier_count"])
        rank_metrics[2].metric("Grupy porównawcze", coverage["comparison_group_count"])
        rank_metrics[3].metric(
            "Przewoźnicy spełniający progi",
            coverage["qualified_carrier_count"],
        )
        if ranking.empty:
            st.info(
                "Brak wystarczających danych historycznych do utworzenia "
                "wiarygodnego rankingu przewoźników."
            )
        else:
            ranking_chart = px.bar(
                ranking.sort_values("estimated_cost_eur", ascending=False),
                x="estimated_cost_eur",
                y="carrier_name",
                orientation="h",
                color="estimated_cost_eur",
                color_continuous_scale=[GREEN, ORANGE, RED],
                labels={
                    "estimated_cost_eur": "Szacowany koszt (EUR)",
                    "carrier_name": "Przewoźnik",
                },
                title="Szacunki przewoźników na podstawie historii",
            )
            ranking_chart.add_vline(
                x=result["predicted_cost_eur"],
                line_color=BLUE,
                line_dash="dash",
                annotation_text="Prognoza AI",
            )
            ranking_chart.update_coloraxes(showscale=False)
            st.plotly_chart(
                style_figure(ranking_chart, height=360),
                width="stretch",
            )
            st.dataframe(
                ranking.head(app_settings["table_rows"]),
                width="stretch",
                hide_index=True,
                column_config={
                    "rank_position": st.column_config.NumberColumn("Pozycja"),
                    "carrier_id": st.column_config.TextColumn("ID przewoźnika"),
                    "carrier_name": st.column_config.TextColumn("Przewoźnik"),
                    "comparable_order_count": st.column_config.NumberColumn(
                        "Porównywalne zlecenia"
                    ),
                    "median_deviation_pct": st.column_config.NumberColumn(
                        "Odchylenie mediany (%)", format="%.2f%%"
                    ),
                    "weighted_cost_per_km_deviation_pct": st.column_config.NumberColumn(
                        "Odchylenie ważonego kosztu/km (%)", format="%.2f%%"
                    ),
                    "median_cost_eur": st.column_config.NumberColumn(
                        "Historyczna mediana (EUR)",
                        format=f"€ %.{app_settings['currency_decimals']}f",
                    ),
                    "reference_median_cost_eur": st.column_config.NumberColumn(
                        "Mediana peerów (EUR)",
                        format=f"€ %.{app_settings['currency_decimals']}f",
                    ),
                    "estimated_cost_eur": st.column_config.NumberColumn(
                        "Szacowany koszt (EUR)",
                        format=f"€ %.{app_settings['currency_decimals']}f",
                    ),
                    "estimated_cost_per_km_eur": st.column_config.NumberColumn(
                        "Szacowany koszt/km (EUR)",
                        format=f"€ %.{app_settings['rate_decimals']}f",
                    ),
                },
            )
            st.caption(
                "Szacunki na podstawie danych historycznych, nie oferty handlowe. "
                "Korekta przewoźnika wynika z jego mediany odchyleń w podobnej "
                "grupie; w rankingu wymagane są co najmniej "
                f"{app_settings['min_orders_per_carrier']} porównywalne zlecenia "
                "w jednej dopasowanej grupie tej symulacji."
            )

        st.subheader("Porównanie otrzymanej oferty")
        carrier_catalog = (
            orders.loc[:, ["carrier_id", "carrier_name"]]
            .drop_duplicates()
            .sort_values("carrier_name")
        )
        carrier_ids = carrier_catalog["carrier_id"].tolist()
        carrier_labels = dict(
            zip(carrier_catalog["carrier_id"], carrier_catalog["carrier_name"])
        )
        with st.form("simulation_offer_form"):
            offer_carrier_id = st.selectbox(
                "Przewoźnik",
                carrier_ids,
                format_func=lambda carrier_id: (
                    f"{carrier_labels[carrier_id]} ({carrier_id})"
                ),
            )
            offered_cost = st.number_input(
                "Oferowana cena (EUR)",
                min_value=0.0,
                value=0.0,
                step=50.0,
                help="Pozostaw 0, jeśli nie chcesz jeszcze porównywać oferty.",
            )
            compare_submitted = st.form_submit_button(
                "Porównaj ofertę",
                type="primary",
            )
        if compare_submitted:
            if offered_cost <= 0:
                st.error("Wprowadź dodatnią cenę oferty.")
            else:
                reference_cost = get_carrier_reference_cost(
                    result,
                    offer_carrier_id,
                )
                try:
                    st.session_state["simulation_offer_result"] = compare_offer(
                        offered_cost_eur=offered_cost,
                        predicted_cost_eur=result["predicted_cost_eur"],
                        carrier_reference_cost_eur=reference_cost,
                        warning_threshold_pct=app_settings["warning_threshold_pct"],
                        high_threshold_pct=app_settings["high_threshold_pct"],
                    )
                    st.session_state["simulation_offer_signature"] = (
                        current_signature,
                        offer_carrier_id,
                        float(offered_cost),
                    )
                except (ValueError, TypeError, KeyError) as error:
                    st.error(f"Nie można porównać oferty: {error}")

        offer_result = st.session_state.get("simulation_offer_result")
        offer_signature = st.session_state.get("simulation_offer_signature")
        if offer_result is not None and offer_signature is not None:
            if offer_signature[0] != current_signature:
                st.info("Zmień lub ponownie porównaj ofertę po nowej symulacji.")
            else:
                recommendation = offer_result["recommendation"]
                if recommendation == "Oferta konkurencyjna":
                    st.success(recommendation)
                elif recommendation == "Oferta wymagająca weryfikacji":
                    st.warning(recommendation)
                else:
                    st.info(recommendation)
                st.caption(
                    f"Poziom ostrzeżenia: {offer_result['warning_level']}. "
                    "Odchylenie jest sygnałem do weryfikacji, a nie dowodem "
                    "zawyżenia ceny."
                )

                offer_metrics = st.columns(4)
                offer_metrics[0].metric(
                    "Różnica od prognozy AI",
                    format_eur(
                        offer_result["difference_from_ai_eur"],
                        app_settings["currency_decimals"],
                    ),
                    f"{offer_result['deviation_from_ai_pct']:.1f}%",
                )
                if offer_result["carrier_reference_cost_eur"] is None:
                    offer_metrics[1].metric("Koszt historyczny", "Brak danych")
                    offer_metrics[2].metric("Różnica od kosztu referencyjnego", "—")
                    offer_metrics[3].metric("Potencjalna oszczędność", "Brak danych")
                    st.info(
                        "Wybrany przewoźnik nie ma wystarczającej historii "
                        "w porównywalnej grupie; nie można wiarygodnie oszacować "
                        "różnicy względem jego kosztu."
                    )
                else:
                    offer_metrics[1].metric(
                        "Szacowany koszt przewoźnika",
                        format_eur(
                            offer_result["carrier_reference_cost_eur"],
                            app_settings["currency_decimals"],
                        ),
                    )
                    offer_metrics[2].metric(
                        "Różnica od kosztu referencyjnego",
                        format_eur(
                            offer_result["difference_from_reference_eur"],
                            app_settings["currency_decimals"],
                        ),
                        (
                            f"{offer_result['deviation_from_reference_pct']:.1f}%"
                        ),
                    )
                    offer_metrics[3].metric(
                        "Potencjalna oszczędność",
                        format_eur(
                            offer_result["potential_savings_eur"],
                            app_settings["currency_decimals"],
                        ),
                    )

                offer_chart_data = [
                    {
                        "Pozycja": "Oferta",
                        "Koszt (EUR)": offer_result["offered_cost_eur"],
                    },
                    {
                        "Pozycja": "Prognoza AI",
                        "Koszt (EUR)": offer_result["predicted_cost_eur"],
                    },
                ]
                if offer_result["carrier_reference_cost_eur"] is not None:
                    offer_chart_data.append(
                        {
                            "Pozycja": "Szacunek historyczny przewoźnika",
                            "Koszt (EUR)": offer_result[
                                "carrier_reference_cost_eur"
                            ],
                        }
                    )
                offer_chart = px.bar(
                    pd.DataFrame(offer_chart_data),
                    x="Pozycja",
                    y="Koszt (EUR)",
                    color="Pozycja",
                    color_discrete_sequence=[ORANGE, BLUE, GREEN],
                    title="Oferta a prognoza i dostępny koszt referencyjny",
                )
                st.plotly_chart(
                    style_figure(offer_chart, height=300),
                    width="stretch",
                )
                st.caption(
                    "Poziom ostrzeżenia opisuje odchylenie od prognozy, "
                    "nie dowodzi zawyżenia ceny. Potencjalna oszczędność "
                    "nie jest gwarantowaną korzyścią."
                )

st.caption(
    "Model został wytrenowany wyłącznie na danych syntetycznych. Nie jest "
    "rzeczywistym cennikiem transportowym ani ofertą przewoźnika."
)
