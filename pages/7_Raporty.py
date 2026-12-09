from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from src.transport_analyzer.analytics.kpi import calculate_kpis
from src.transport_analyzer.data.repository import (
    DEFAULT_DATA_PATH,
    load_transport_data,
)
from src.transport_analyzer.ml.forecasting import (
    dataset_fingerprint,
    load_or_train_model,
)
from src.transport_analyzer.services.report_export import (
    REPORT_SHEETS,
    apply_report_filters,
    build_report_sheets,
    generate_excel_report,
)
from src.transport_analyzer.services.settings import (
    default_filter_values,
    get_session_settings,
)


BACKGROUND_COLOR = "#0F172A"
PANEL_COLOR = "#1E293B"
TEXT_COLOR = "#F8FAFC"

st.set_page_config(
    page_title="Raporty | AI Transport Cost Analyzer",
    page_icon="📑",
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


def format_eur(value: float | None, decimals: int = 2) -> str:
    if value is None or pd.isna(value):
        return "—"
    whole, _, fractional = f"{value:,.{decimals}f}".partition(".")
    decimal_part = f",{fractional}" if decimals else ""
    return f"{whole.replace(',', ' ')}{decimal_part} €"


@st.cache_resource(show_spinner=False)
def load_forecast_evaluation(
    fingerprint: str,
    _orders: pd.DataFrame,
) -> dict:
    return load_or_train_model(_orders)


def make_report_signature(
    fingerprint: str,
    filters: dict,
    selected_sheets: list[str],
    analysis_settings: dict,
) -> tuple:
    date_range = filters.get("date_range")
    normalized_dates = (
        tuple(value.isoformat() if value is not None else None for value in date_range)
        if date_range is not None
        else None
    )
    return (
        fingerprint,
        tuple(selected_sheets),
        normalized_dates,
        tuple(filters.get("origin_countries") or ()),
        tuple(filters.get("destination_countries") or ()),
        tuple(filters.get("carrier_ids") or ()),
        tuple(filters.get("transport_types") or ()),
        tuple(filters.get("vehicle_types") or ()),
        tuple(sorted(analysis_settings.items())),
    )


st.title("Raporty i eksport danych")
st.caption(
    "Przygotuj filtrowany raport analityczny w Excelu. "
    "Wszystkie źródłowe zlecenia są syntetyczne."
)

csv_was_missing = not DEFAULT_DATA_PATH.is_file()
try:
    orders = load_transport_data()
except (OSError, ValueError, TypeError, KeyError, pd.errors.ParserError) as error:
    st.error(f"Nie można wczytać lub zweryfikować danych transportowych: {error}")
    st.stop()

if orders.empty:
    st.error("Brak danych transportowych do raportowania.")
    st.stop()

if csv_was_missing:
    st.info("Nie znaleziono CSV. Utworzono nowy syntetyczny zestaw zleceń.")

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
carrier_labels = dict(zip(carrier_catalog["carrier_id"], carrier_catalog["carrier_name"]))

with st.sidebar:
    st.header("Filtry raportu")
    st.caption("Wszystkie wybrane kryteria są stosowane łącznie.")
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
    selected_carriers = st.multiselect(
        "Przewoźnik",
        options=carrier_ids,
        default=carrier_ids,
        format_func=lambda carrier_id: (
            f"{carrier_labels[carrier_id]} ({carrier_id})"
        ),
    )
    selected_transport_types = st.multiselect(
        "Rodzaj transportu",
        options=("FTL", "LTL"),
        default=default_filters["transport_types"],
    )
    selected_vehicles = st.multiselect(
        "Typ pojazdu",
        options=vehicle_options,
        default=vehicle_options,
    )

if isinstance(date_selection, (tuple, list)):
    if len(date_selection) == 2:
        selected_date_range = (date_selection[0], date_selection[1])
    elif len(date_selection) == 1:
        selected_date_range = (date_selection[0],)
    else:
        selected_date_range = None
else:
    selected_date_range = (date_selection,)

report_filters = {
    "date_range": selected_date_range,
    "origin_countries": selected_origins,
    "destination_countries": selected_destinations,
    "carrier_ids": selected_carriers,
    "transport_types": selected_transport_types,
    "vehicle_types": selected_vehicles,
}

try:
    filtered_orders = apply_report_filters(orders, **report_filters)
    kpis = calculate_kpis(filtered_orders)
except (ValueError, TypeError, KeyError) as error:
    st.error(f"Nie można zastosować filtrów raportu: {error}")
    st.stop()

st.subheader("Zakres raportu")
selected_sheets = st.multiselect(
    "Arkusze do uwzględnienia",
    options=REPORT_SHEETS,
    default=list(REPORT_SHEETS),
    help="Domyślnie zaznaczone są wszystkie dostępne arkusze.",
)

if filtered_orders.empty:
    st.warning(
        "Filtry nie zwróciły transportów. Możesz nadal pobrać raport z pustymi "
        "arkuszami danych i podsumowaniem zerowych wyników."
    )

metric_columns = st.columns(4)
metric_columns[0].metric(
    "Transporty po filtrach",
    f"{kpis['transport_count']:,}".replace(",", " "),
)
metric_columns[1].metric(
    "Łączny koszt transportu",
    format_eur(kpis["total_cost_eur"], app_settings["currency_decimals"]),
)
metric_columns[2].metric(
    "Średni koszt transportu",
    format_eur(kpis["average_cost_eur"], app_settings["currency_decimals"]),
)
metric_columns[3].metric(
    "Ważony koszt/km",
    format_eur(kpis["average_cost_per_km_eur"], app_settings["rate_decimals"]),
)

preview_columns = st.columns(3)
preview_columns[0].metric("Przewoźnicy", str(kpis["carrier_count"]))
preview_columns[1].metric(
    "Anomalie oznaczone przez generator",
    str(kpis["anomaly_count"]),
)
preview_columns[2].metric(
    "Zakres dat",
    (
        f"{filtered_orders['transport_date'].min():%Y-%m-%d} – "
        f"{filtered_orders['transport_date'].max():%Y-%m-%d}"
        if not filtered_orders.empty
        else "Brak danych"
    ),
)
st.caption(
    f"Źródło: lokalne, syntetyczne dane transportowe · "
    f"podgląd wygenerowano {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %Z}."
)

with st.expander("Podgląd transportów uwzględnionych w raporcie"):
    st.dataframe(
        filtered_orders.head(app_settings["table_rows"]),
        width="stretch",
        hide_index=True,
    )

data_fingerprint = dataset_fingerprint(orders)
current_signature = make_report_signature(
    data_fingerprint,
    report_filters,
    selected_sheets,
    app_settings,
)
model_result = None
if {"Anomalie", "Prognozowanie AI"}.intersection(selected_sheets):
    try:
        with st.spinner("Wczytywanie ewaluacji modelu do raportu..."):
            model_result = load_forecast_evaluation(data_fingerprint, orders)
    except (OSError, ValueError, TypeError, KeyError, EOFError, ImportError) as error:
        st.error(f"Nie można przygotować wyników modelu dla raportu: {error}")
        st.stop()

if st.button(
    "Generuj raport Excel",
    type="primary",
    disabled=not selected_sheets,
):
    try:
        with st.spinner("Tworzenie skoroszytu Excel w pamięci..."):
            generated_at = datetime.now().astimezone()
            sheets = build_report_sheets(
                orders,
                model_result,
                selected_sheets=selected_sheets,
                filters=report_filters,
                analysis_settings=app_settings,
                generated_at=generated_at,
            )
            report_bytes = generate_excel_report(sheets)
            st.session_state["transport_report_bytes"] = report_bytes
            st.session_state["transport_report_signature"] = current_signature
            st.session_state["transport_report_generated_at"] = generated_at
    except (OSError, ValueError, TypeError, KeyError, ImportError) as error:
        st.error(f"Nie można wygenerować raportu: {error}")

saved_signature = st.session_state.get("transport_report_signature")
if (
    saved_signature == current_signature
    and st.session_state.get("transport_report_bytes")
):
    generated_at = st.session_state["transport_report_generated_at"]
    st.success(
        f"Raport gotowy · wygenerowano {generated_at:%Y-%m-%d %H:%M:%S %Z} · "
        f"{len(selected_sheets)} arkuszy."
    )
    st.download_button(
        "Pobierz raport Excel",
        data=st.session_state["transport_report_bytes"],
        file_name=f"raport_transportowy_{generated_at:%Y%m%d_%H%M%S}.xlsx",
        mime=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
        type="primary",
        use_container_width=True,
    )
elif saved_signature is not None and saved_signature != current_signature:
    st.info("Zmieniono filtry lub arkusze. Wygeneruj raport ponownie.")

st.caption(
    "Prognozy i metryki pochodzą z istniejącego RandomForestRegressor. "
    "Wyniki dla rekordów spoza niezależnego testu są oznaczone jako diagnostyczne. "
    "Dane i wyniki nie stanowią rzeczywistych ofert transportowych."
)
