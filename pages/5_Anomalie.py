from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.transport_analyzer.data.repository import (
    DEFAULT_DATA_PATH,
    load_transport_data,
)
from src.transport_analyzer.ml.anomaly_detection import (
    DEFAULT_HIGH_THRESHOLD_PCT,
    DEFAULT_WARNING_THRESHOLD_PCT,
    WARNING_LEVELS,
    aggregate_warning_counts_by_carrier,
    build_test_detection_results,
    confusion_matrix_frame,
    evaluate_detection,
    filter_detection_results,
)
from src.transport_analyzer.ml.forecasting import load_or_train_model
from src.transport_analyzer.services.settings import get_session_settings


BACKGROUND_COLOR = "#0F172A"
PANEL_COLOR = "#1E293B"
BLUE = "#3B82F6"
GREEN = "#22C55E"
ORANGE = "#F59E0B"
RED = "#EF4444"
TEXT_COLOR = "#F8FAFC"

WARNING_COLORS = {
    "Brak ostrzeżenia": "#64748B",
    "Umiarkowane ostrzeżenie": ORANGE,
    "Wysokie ostrzeżenie": RED,
}

st.set_page_config(
    page_title="Wykrywanie anomalii | AI Transport Cost Analyzer",
    page_icon="🚨",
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
    whole, fractional = f"{value:,.{decimals}f}".split(".")
    return f"{whole.replace(',', ' ')},{fractional} €"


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


st.title("Wykrywanie potencjalnie zawyżonych stawek")
st.caption(
    "Porównanie kosztu rzeczywistego z prognozą istniejącego Random Forest. "
    "Analiza nie jest automatycznym potwierdzeniem błędnej ceny."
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
    st.error("Brak transportów do analizy.")
    st.stop()

try:
    with st.spinner("Wczytywanie modelu prognozującego..."):
        forecasting_result = load_or_train_model(orders)
    reference_results = build_test_detection_results(
        orders,
        forecasting_result,
        warning_threshold_pct=DEFAULT_WARNING_THRESHOLD_PCT,
        high_threshold_pct=DEFAULT_HIGH_THRESHOLD_PCT,
    )
except (OSError, ValueError, TypeError, KeyError, EOFError, ImportError) as error:
    st.error(f"Nie można przygotować niezależnej analizy testowej: {error}")
    st.stop()

if reference_results.empty:
    st.error("Niezależny zbiór testowy nie zawiera transportów do analizy.")
    st.stop()

reference_metrics = evaluate_detection(reference_results)
minimum_test_date = pd.to_datetime(reference_results["transport_date"]).min().date()
maximum_test_date = pd.to_datetime(reference_results["transport_date"]).max().date()
carrier_options = sorted(reference_results["carrier_name"].dropna().unique())
country_options = sorted(
    set(reference_results["origin_country"].dropna())
    | set(reference_results["destination_country"].dropna())
)

with st.sidebar:
    st.header("Ustawienia i filtry")
    st.caption(
        "Progi konfiguruje się na stronie Ustawienia. Referencyjne metryki "
        "testowe pozostają niezmienne."
    )
    warning_threshold = app_settings["warning_threshold_pct"]
    high_threshold = app_settings["high_threshold_pct"]
    st.caption(
        f"Progi bieżące: umiarkowany >{warning_threshold:g}% · "
        f"wysoki >{high_threshold:g}%."
    )

    date_selection = st.date_input(
        "Zakres dat testowych",
        value=(minimum_test_date, maximum_test_date),
        min_value=minimum_test_date,
        max_value=maximum_test_date,
    )
    selected_carriers = st.multiselect(
        "Przewoźnik",
        options=carrier_options,
        default=carrier_options,
    )
    selected_origins = st.multiselect(
        "Kraj załadunku",
        options=country_options,
        default=country_options,
    )
    selected_destinations = st.multiselect(
        "Kraj dostawy",
        options=country_options,
        default=country_options,
    )
    selected_transport_types = st.multiselect(
        "Rodzaj transportu",
        options=("FTL", "LTL"),
        default=("FTL", "LTL"),
    )
    selected_warning_levels = st.multiselect(
        "Poziom ostrzeżenia",
        options=WARNING_LEVELS,
        default=WARNING_LEVELS,
    )
    minimum_deviation = st.slider(
        "Minimalne odchylenie (%)",
        min_value=-100.0,
        max_value=300.0,
        value=-100.0,
        step=5.0,
    )

try:
    selected_results = build_test_detection_results(
        orders,
        forecasting_result,
        warning_threshold_pct=warning_threshold,
        high_threshold_pct=high_threshold,
    )
    if isinstance(date_selection, (tuple, list)):
        if len(date_selection) == 2:
            selected_date_range = (date_selection[0], date_selection[1])
        elif len(date_selection) == 1:
            selected_date_range = (date_selection[0], date_selection[0])
        else:
            selected_date_range = None
    else:
        selected_date_range = (date_selection, date_selection)
    filtered_results = filter_detection_results(
        selected_results,
        date_range=selected_date_range,
        carrier_names=selected_carriers,
        origin_countries=selected_origins,
        destination_countries=selected_destinations,
        transport_types=selected_transport_types,
        warning_levels=selected_warning_levels,
        minimum_deviation_pct=minimum_deviation,
    )
except (ValueError, TypeError, KeyError) as error:
    st.error(f"Nie można zastosować wybranych ustawień: {error}")
    st.stop()

st.info(
    "Do prognoz i detekcji wykorzystano wyłącznie cechy transportu. "
    "`is_anomaly` nie jest cechą modelu — służy wyłącznie do porównania "
    "ostrzeżeń z kontrolowanymi etykietami generatora na niezależnym teście."
)
st.caption(
    (
        f"Referencyjna ewaluacja obejmuje cały chronologiczny test: "
        f"{reference_metrics['support']:,} transportów z dat "
        f"{minimum_test_date:%Y-%m-%d}–{maximum_test_date:%Y-%m-%d}. "
        "Progi 15%/30% są demonstracyjne, nie zostały dobrane na tym zbiorze."
    ).replace(",", " ")
)

warning_count = int(filtered_results["is_detected"].sum())
scope_count = len(filtered_results)
warning_share = warning_count / scope_count * 100 if scope_count else 0.0
positive_deviation_total = float(
    filtered_results["deviation_eur"].clip(lower=0).sum()
)
kpi_columns = st.columns(4)
kpi_columns[0].metric(
    "Transporty w wybranym zakresie",
    f"{scope_count:,}".replace(",", " "),
)
kpi_columns[1].metric(
    "Ostrzeżenia AI w wybranym zakresie",
    f"{warning_count:,}".replace(",", " "),
)
kpi_columns[2].metric("Udział ostrzeżeń w zakresie", f"{warning_share:.1f}%")
kpi_columns[3].metric(
    "Suma dodatnich różnic w zakresie",
    format_eur(positive_deviation_total, app_settings["currency_decimals"]),
    help="Suma różnic koszt minus prognoza; nie jest gwarantowaną oszczędnością.",
)
st.caption(
    "Karty KPI, wykresy i tabela odnoszą się do bieżącego zakresu filtrów. "
    "Metryki skuteczności poniżej zawsze dotyczą pełnego, nieprzefiltrowanego testu."
)

st.subheader("Ocena na niezależnym zbiorze testowym")
st.caption(
    "Wyniki poniżej są stałą oceną przy demonstracyjnym progu wykrycia >15%. "
    "Nie zmieniają się po filtrach ani po modyfikacji progów scenariusza."
)
metric_columns = st.columns(3)
metric_columns[0].metric("Precision", f"{reference_metrics['precision']:.3f}")
metric_columns[1].metric("Recall", f"{reference_metrics['recall']:.3f}")
metric_columns[2].metric("F1-score", f"{reference_metrics['f1_score']:.3f}")

count_columns = st.columns(4)
count_columns[0].metric("True Positives", str(reference_metrics["true_positives"]))
count_columns[1].metric("False Positives", str(reference_metrics["false_positives"]))
count_columns[2].metric("False Negatives", str(reference_metrics["false_negatives"]))
count_columns[3].metric("True Negatives", str(reference_metrics["true_negatives"]))
st.caption(
    f"Etykiety generatora: {reference_metrics['generator_anomalies']} · "
    f"ostrzeżenia AI przy progu referencyjnym: "
    f"{reference_metrics['detected_anomalies']}. To odrębne zbiory; "
    "wynik dodatni oznacza sygnał do weryfikacji, nie potwierdzenie zawyżenia."
)

st.subheader("Wyniki analizy w wybranym zakresie")
if filtered_results.empty:
    st.warning("Brak transportów spełniających filtry.")
else:
    warning_rows = filtered_results.loc[filtered_results["is_detected"]]
    if not warning_rows.empty:
        strongest_warning = warning_rows.sort_values(
            "deviation_pct", ascending=False
        ).iloc[0]
        st.warning(
            f"Zlecenie {strongest_warning['order_id']}: koszt transportu "
            f"przekracza prognozę modelu AI o "
            f"{strongest_warning['deviation_pct']:.1f}%. "
            "Zalecana jest weryfikacja stawki — odchylenie nie jest dowodem "
            "zawyżenia ceny."
        )
    else:
        st.info("W wybranym zakresie nie ma transportów przekraczających próg.")

table_columns = (
    "order_id",
    "transport_date",
    "carrier_name",
    "origin_country",
    "destination_country",
    "distance_km",
    "transport_type",
    "transport_cost_eur",
    "predicted_cost_eur",
    "deviation_eur",
    "deviation_pct",
    "warning_level",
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
    "transport_cost_eur": "Koszt rzeczywisty (EUR)",
    "predicted_cost_eur": "Koszt prognozowany AI (EUR)",
    "deviation_eur": "Różnica (EUR)",
    "deviation_pct": "Odchylenie (%)",
    "warning_level": "Poziom ostrzeżenia",
    "is_anomaly": "Anomalia generatora",
}
display_table = filtered_results.loc[:, table_columns].rename(
    columns=table_labels
)
st.dataframe(
    display_table.head(app_settings["table_rows"]),
    width="stretch",
    height=380,
    hide_index=True,
    column_config={
        "Data": st.column_config.DateColumn("Data", format="YYYY-MM-DD"),
        "Odległość (km)": st.column_config.NumberColumn(
            "Odległość (km)", format="%d km"
        ),
        "Koszt rzeczywisty (EUR)": st.column_config.NumberColumn(
            "Koszt rzeczywisty (EUR)",
            format=f"€ %.{app_settings['currency_decimals']}f",
        ),
        "Koszt prognozowany AI (EUR)": st.column_config.NumberColumn(
            "Koszt prognozowany AI (EUR)",
            format=f"€ %.{app_settings['currency_decimals']}f",
        ),
        "Różnica (EUR)": st.column_config.NumberColumn(
            "Różnica (EUR)",
            format=f"€ %.{app_settings['currency_decimals']}f",
        ),
        "Odchylenie (%)": st.column_config.NumberColumn(
            "Odchylenie (%)", format="%.2f%%"
        ),
        "Anomalia generatora": st.column_config.CheckboxColumn(
            "Anomalia generatora"
        ),
    },
)

st.subheader("Wizualizacje")
deviation_chart = px.histogram(
    filtered_results,
    x="deviation_pct",
    color="warning_level",
    nbins=45,
    barmode="overlay",
    opacity=0.8,
    color_discrete_map=WARNING_COLORS,
    labels={
        "deviation_pct": "Odchylenie kosztu od prognozy (%)",
        "warning_level": "Poziom ostrzeżenia",
    },
    title="Rozkład odchyleń procentowych",
)
deviation_chart.add_vline(
    x=warning_threshold,
    line_color=ORANGE,
    line_dash="dash",
    annotation_text=f"Próg {warning_threshold:.0f}%",
)

carrier_summary = aggregate_warning_counts_by_carrier(filtered_results)
carrier_chart = px.bar(
    carrier_summary.sort_values("warning_count", ascending=True),
    x="warning_count",
    y="carrier_name",
    orientation="h",
    color="warning_count",
    color_continuous_scale=[PANEL_COLOR, RED],
    labels={
        "warning_count": "Liczba ostrzeżeń AI",
        "carrier_name": "Przewoźnik",
    },
    title="Przewoźnicy według liczby ostrzeżeń",
)
carrier_chart.update_layout(coloraxis_showscale=False)

left, right = st.columns(2)
with left:
    st.plotly_chart(style_figure(deviation_chart), width="stretch")
with right:
    st.plotly_chart(style_figure(carrier_chart, height=440), width="stretch")

comparison_chart = px.scatter(
    filtered_results,
    x="predicted_cost_eur",
    y="transport_cost_eur",
    color="warning_level",
    color_discrete_map=WARNING_COLORS,
    hover_data=[
        "order_id",
        "carrier_name",
        "deviation_pct",
        "is_anomaly",
    ],
    labels={
        "predicted_cost_eur": "Koszt prognozowany AI (EUR)",
        "transport_cost_eur": "Koszt rzeczywisty (EUR)",
        "warning_level": "Poziom ostrzeżenia",
        "is_anomaly": "Anomalia generatora",
    },
    title="Koszt rzeczywisty a prognoza AI",
)
if not filtered_results.empty:
    maximum_cost = float(
        max(
            filtered_results["predicted_cost_eur"].max(),
            filtered_results["transport_cost_eur"].max(),
        )
    )
    comparison_chart.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=maximum_cost,
        y1=maximum_cost,
        line={"color": TEXT_COLOR, "dash": "dash"},
    )

matrix_frame = confusion_matrix_frame(reference_metrics)
matrix_chart = px.imshow(
    matrix_frame,
    text_auto=True,
    aspect="auto",
    color_continuous_scale=[PANEL_COLOR, BLUE],
    labels={
        "x": "Decyzja AI",
        "y": "Etykieta generatora",
        "color": "Liczba transportów",
    },
    title="Macierz pomyłek — pełny test, próg referencyjny 15%",
)
matrix_chart.update_layout(coloraxis_showscale=False)

left, right = st.columns(2)
with left:
    st.plotly_chart(style_figure(comparison_chart, height=430), width="stretch")
with right:
    st.plotly_chart(style_figure(matrix_chart, height=430), width="stretch")

largest_positive = filtered_results.loc[
    filtered_results["deviation_eur"] > 0
].nlargest(15, "deviation_eur")
largest_chart = px.bar(
    largest_positive.sort_values("deviation_eur", ascending=True),
    x="deviation_eur",
    y="order_id",
    color="warning_level",
    color_discrete_map=WARNING_COLORS,
    orientation="h",
    hover_data=["carrier_name", "deviation_pct", "transport_cost_eur"],
    labels={
        "deviation_eur": "Różnica kosztu względem prognozy (EUR)",
        "order_id": "Numer zlecenia",
        "warning_level": "Poziom ostrzeżenia",
    },
    title="Największe dodatnie odchylenia",
)
st.plotly_chart(style_figure(largest_chart, height=480), width="stretch")

st.caption(
    "Metoda: rzeczywisty koszt minus prognoza Random Forest. Odchylenie "
    "procentowe dzielone jest przez prognozę; wartości powyżej progu oznaczają "
    "potencjalny sygnał do sprawdzenia. Porównanie nie uwzględnia wszystkich "
    "warunków handlowych ani dostępności przewoźnika."
)
