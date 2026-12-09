from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.transport_analyzer.data.repository import (
    DEFAULT_DATA_PATH,
    load_transport_data,
)
from src.transport_analyzer.data.schemas import (
    COUNTRY_CITIES,
    VEHICLE_SPECIFICATIONS,
)
from src.transport_analyzer.ml.forecasting import (
    MODEL_ARTIFACT_PATH,
    assess_prediction_coverage,
    load_or_train_model,
    predict_cost,
    prediction_interval,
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
    page_title="Prognozowanie | AI Transport Cost Analyzer",
    page_icon="🤖",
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


st.title("Prognozowanie kosztów transportu")
st.caption(
    "RandomForestRegressor · 160 drzew · ewaluacja chronologiczna · "
    "wyłącznie dane syntetyczne"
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
    st.error("Brak zleceń do trenowania i oceny modelu.")
    st.stop()

artifact_was_present = MODEL_ARTIFACT_PATH.is_file()
try:
    with st.spinner("Przygotowywanie modelu i ewaluacji na danych testowych..."):
        evaluation = load_or_train_model(orders)
except (OSError, ValueError, TypeError, KeyError, EOFError, ImportError) as error:
    st.error(f"Nie można przygotować modelu prognozującego: {error}")
    st.stop()

if evaluation["loaded_from_disk"]:
    st.success("Wczytano lokalny model zgodny z bieżącym zbiorem danych.")
elif artifact_was_present:
    st.success(
        "Artefakt nie pasował do zbioru lub wersji biblioteki; "
        "model został ponownie wytrenowany."
    )
else:
    st.success("Model został wytrenowany i zapisany lokalnie.")

st.info(
    "Model bazowy wyklucza oznaczone anomalie wyłącznie z części treningowej. "
    "Podział chronologiczny wykonano przed filtrowaniem; zbiór testowy pozostał "
    "niezmieniony i zawiera także anomalie generatora. Są to etykiety syntetyczne, "
    "a nie wynik detekcji AI."
)

overview_columns = st.columns(4)
overview_columns[0].metric(
    "Rekordy użyte do treningu",
    f"{evaluation['training_rows']:,}".replace(",", " "),
)
overview_columns[1].metric(
    "Rekordy w teście",
    f"{evaluation['test_rows']:,}".replace(",", " "),
)
overview_columns[2].metric(
    "Anomalie wyłączone z treningu",
    f"{evaluation['training_anomalies_excluded']:,}".replace(",", " "),
)
overview_columns[3].metric(
    "Oznaczone anomalie w teście",
    f"{evaluation['test_anomaly_count']:,}".replace(",", " "),
)
st.caption(
    f"Trening: {evaluation['train_start_date']} – {evaluation['train_end_date']} · "
    f"test: {evaluation['test_start_date']} – {evaluation['test_end_date']}. "
    f"Podział chronologiczny wyznaczono przed wykluczeniem anomalii."
)

st.subheader("Metryki na niezależnym zbiorze testowym")
random_forest_metrics = evaluation["metrics"]["Random Forest"]
baseline_metrics = evaluation["metrics"]["Model bazowy"]
metric_columns = st.columns(3)
metric_columns[0].metric(
    "MAE · Random Forest",
    format_eur(
        random_forest_metrics["MAE"],
        app_settings["currency_decimals"],
    ),
    help="Średnia bezwzględna różnica między prognozą i kosztem rzeczywistym.",
)
metric_columns[1].metric(
    "RMSE · Random Forest",
    format_eur(
        random_forest_metrics["RMSE"],
        app_settings["currency_decimals"],
    ),
    help="Pierwiastek średniego błędu kwadratowego; silniej reaguje na duże błędy.",
)
metric_columns[2].metric(
    "R² · Random Forest",
    f"{random_forest_metrics['R2']:.3f}",
    help="Wynik może być ujemny, jeśli model wypada gorzej niż prognoza średnią.",
)

metrics_table = pd.DataFrame.from_dict(evaluation["metrics"], orient="index")
metrics_table.index.name = "Model"
metrics_table = metrics_table.rename(
    columns={
        "MAE": "MAE (EUR)",
        "RMSE": "RMSE (EUR)",
        "R2": "R²",
        "MAPE_pct": "MAPE (%)",
    }
)
st.dataframe(
    metrics_table,
    width="stretch",
    column_config={
        "MAE (EUR)": st.column_config.NumberColumn(
            "MAE (EUR)",
            format=f"€ %.{app_settings['currency_decimals']}f",
        ),
        "RMSE (EUR)": st.column_config.NumberColumn(
            "RMSE (EUR)",
            format=f"€ %.{app_settings['currency_decimals']}f",
        ),
        "R²": st.column_config.NumberColumn("R²", format="%.4f"),
        "MAPE (%)": st.column_config.NumberColumn("MAPE (%)", format="%.2f%%"),
    },
)
st.caption(
    "Model bazowy to DummyRegressor przewidujący medianę kosztu z danych "
    "treningowych. MAPE podano w procentach. Metryki obejmują testowe anomalie, "
    "więc nie opisują wyłącznie typowych stawek."
)

actual = np.asarray(evaluation["test_actual"], dtype=float)
predictions = np.asarray(evaluation["test_predictions"], dtype=float)
baseline_predictions = np.asarray(evaluation["baseline_predictions"], dtype=float)
anomaly_flags = np.asarray(evaluation["test_anomaly_flags"], dtype=bool)
test_results = pd.DataFrame(
    {
        "Data": pd.to_datetime(evaluation["test_dates"]),
        "Koszt rzeczywisty": actual,
        "Random Forest": predictions,
        "Model bazowy": baseline_predictions,
        "Błąd prognozy (EUR)": predictions - actual,
        "Anomalia generatora": anomaly_flags,
    }
)

st.subheader("Rzeczywiste i prognozowane koszty")
cost_chart = go.Figure()
for column, color in (
    ("Koszt rzeczywisty", TEXT_COLOR),
    ("Random Forest", BLUE),
    ("Model bazowy", ORANGE),
):
    cost_chart.add_trace(
        go.Scatter(
            x=test_results["Data"],
            y=test_results[column],
            mode="lines",
            name=column,
            line={"color": color, "width": 2},
        )
    )
flagged_rows = test_results.loc[test_results["Anomalia generatora"]]
if not flagged_rows.empty:
    cost_chart.add_trace(
        go.Scatter(
            x=flagged_rows["Data"],
            y=flagged_rows["Koszt rzeczywisty"],
            mode="markers",
            name="Oznaczona anomalia",
            marker={"color": RED, "size": 8, "symbol": "x"},
        )
    )
cost_chart.update_layout(
    title="Koszt rzeczywisty i prognozy w chronologicznym zbiorze testowym",
    xaxis_title="Data transportu",
    yaxis_title="Koszt (EUR)",
    hovermode="x unified",
)
st.plotly_chart(style_figure(cost_chart, height=430), width="stretch")

error_chart = px.histogram(
    test_results,
    x="Błąd prognozy (EUR)",
    nbins=40,
    labels={"Błąd prognozy (EUR)": "Prognoza minus koszt rzeczywisty (EUR)"},
    title="Rozkład błędów prognozy Random Forest",
    color_discrete_sequence=[ORANGE],
)
error_chart.add_vline(x=0, line_color=TEXT_COLOR, line_dash="dash")
st.plotly_chart(style_figure(error_chart), width="stretch")

st.subheader("Permutation importance")
importance = evaluation["permutation_importance"].head(10).sort_values(
    "sredni_spadek_wyniku", ascending=True
)
importance_chart = px.bar(
    importance,
    x="sredni_spadek_wyniku",
    y="cecha",
    orientation="h",
    error_x="odchylenie",
    labels={
        "sredni_spadek_wyniku": "Wzrost błędu MAE po permutacji (EUR)",
        "cecha": "Cecha",
        "odchylenie": "Odchylenie między permutacjami",
    },
    title="Wpływ cech na wynik modelu (test)",
    color_discrete_sequence=[GREEN],
)
st.plotly_chart(style_figure(importance_chart, height=420), width="stretch")
st.caption(
    "Permutation importance mierzy zmianę jakości predykcji po przetasowaniu "
    "wartości cechy w zbiorze testowym. Nie jest dowodem związku przyczynowego."
)

with st.expander("Podgląd wyników zbioru testowego"):
    st.dataframe(
        test_results.head(app_settings["table_rows"]),
        width="stretch",
        hide_index=True,
        column_config={
            "Data": st.column_config.DateColumn("Data", format="YYYY-MM-DD"),
            "Koszt rzeczywisty": st.column_config.NumberColumn(
                "Koszt rzeczywisty",
                format=f"€ %.{app_settings['currency_decimals']}f",
            ),
            "Random Forest": st.column_config.NumberColumn(
                "Random Forest",
                format=f"€ %.{app_settings['currency_decimals']}f",
            ),
            "Model bazowy": st.column_config.NumberColumn(
                "Model bazowy",
                format=f"€ %.{app_settings['currency_decimals']}f",
            ),
            "Błąd prognozy (EUR)": st.column_config.NumberColumn(
                "Błąd prognozy (EUR)",
                format=f"€ %.{app_settings['currency_decimals']}f",
            ),
        },
    )

st.subheader("Prognoza nowego transportu")
st.caption(
    "Prognoza nie uwzględnia konkretnego przewoźnika. Wprowadź parametry "
    "zlecenia, aby porównać ofertę z oszacowaniem modelu."
)
countries = sorted(COUNTRY_CITIES)
with st.form("transport_forecast_form"):
    route_columns = st.columns(2)
    origin_default = app_settings["default_origin_country"]
    destination_default = app_settings["default_destination_country"]
    with route_columns[0]:
        origin_country = st.selectbox(
            "Kraj załadunku",
            countries,
            index=(
                countries.index(origin_default)
                if origin_default in countries
                else 0
            ),
        )
        destination_country = st.selectbox(
            "Kraj dostawy",
            countries,
            index=(
                countries.index(destination_default)
                if destination_default in countries
                else (1 if len(countries) > 1 else 0)
            ),
        )
    input_columns = st.columns(3)
    transport_type_options = ("FTL", "LTL")
    default_transport_type = app_settings["default_transport_type"]
    with input_columns[0]:
        transport_type = st.selectbox(
            "Rodzaj transportu",
            transport_type_options,
            index=(
                transport_type_options.index(default_transport_type)
                if default_transport_type in transport_type_options
                else 0
            ),
        )
    available_vehicles = [
        vehicle
        for vehicle, specification in VEHICLE_SPECIFICATIONS.items()
        if specification[0] == transport_type
    ]
    with input_columns[1]:
        vehicle_type = st.selectbox("Typ pojazdu", available_vehicles)
    vehicle_capacity = VEHICLE_SPECIFICATIONS[vehicle_type]
    minimum_weight = vehicle_capacity[2]
    maximum_weight = vehicle_capacity[1]
    default_weight = (minimum_weight + maximum_weight) // 2
    with input_columns[2]:
        weight_kg = st.number_input(
            "Masa ładunku (kg)",
            min_value=minimum_weight,
            max_value=maximum_weight,
            value=default_weight,
            step=100,
        )
    detail_columns = st.columns(2)
    with detail_columns[0]:
        distance_km = st.number_input(
            "Odległość (km)",
            min_value=1,
            max_value=20_000,
            value=500,
            step=25,
        )
    with detail_columns[1]:
        forecast_date = st.date_input(
            "Data transportu",
            value=pd.to_datetime(orders["transport_date"]).max().date(),
        )
    submitted = st.form_submit_button("Prognozuj koszt", type="primary")

if submitted:
    new_order = pd.DataFrame(
        [
            {
                "distance_km": distance_km,
                "origin_country": origin_country,
                "destination_country": destination_country,
                "transport_type": transport_type,
                "vehicle_type": vehicle_type,
                "weight_kg": weight_kg,
                "transport_date": pd.Timestamp(forecast_date),
            }
        ]
    )
    try:
        point_estimate = predict_cost(evaluation, new_order)
        lower_bound, upper_bound = prediction_interval(evaluation, point_estimate)
        prediction_coverage = assess_prediction_coverage(
            orders,
            evaluation,
            new_order.iloc[0].to_dict(),
            min_similar_observations=app_settings["min_group_observations"],
        )
    except (ValueError, TypeError, KeyError) as error:
        st.error(f"Nie można obliczyć prognozy: {error}")
    else:
        result_columns = st.columns(3)
        result_columns[0].metric(
            "Prognoza AI",
            format_eur(point_estimate[0], app_settings["currency_decimals"]),
        )
        result_columns[1].metric(
            "Dolna granica orientacyjna",
            format_eur(lower_bound[0], app_settings["currency_decimals"]),
        )
        result_columns[2].metric(
            "Górna granica orientacyjna",
            format_eur(upper_bound[0], app_settings["currency_decimals"]),
        )
        st.caption(
            "Zakres orientacyjny wyznaczono z 10. i 90. percentyla błędów na "
            "zbiorze testowym. Nie jest to formalny ani skalibrowany przedział "
            "ufności i może obejmować błędy obserwowane dla anomalii."
        )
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
            "matematycznej dla pojedynczej prognozy."
        )

st.caption(
    "Model został nauczony wyłącznie na danych syntetycznych. Nie jest "
    "rzeczywistym cennikiem, ofertą przewoźnika ani gwarancją ceny."
)
