from __future__ import annotations

import pandas as pd
import streamlit as st

from src.transport_analyzer.data.repository import load_transport_data
from src.transport_analyzer.data.schemas import COUNTRY_CITIES
from src.transport_analyzer.ml.forecasting import MODEL_ARTIFACT_PATH, load_model
from src.transport_analyzer.services.settings import (
    ALL_FILTER_VALUE,
    APP_VERSION,
    DEFAULT_SETTINGS,
    get_session_settings,
    validate_settings,
)


BACKGROUND_COLOR = "#0F172A"
PANEL_COLOR = "#1E293B"
TEXT_COLOR = "#F8FAFC"

st.set_page_config(
    page_title="Ustawienia | AI Transport Cost Analyzer",
    page_icon="⚙️",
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


def _reset_settings() -> None:
    for key, value in DEFAULT_SETTINGS.items():
        st.session_state[key] = value
        st.session_state[f"settings_editor_{key}"] = value


try:
    app_settings = get_session_settings(st.session_state)
except ValueError as error:
    st.error(f"Nie można wczytać ustawień: {error}")
    st.stop()

for key, value in app_settings.items():
    editor_key = f"settings_editor_{key}"
    if editor_key not in st.session_state:
        st.session_state[editor_key] = value

st.title("Ustawienia aplikacji")
st.caption("Konfiguracja obowiązuje w bieżącej sesji przeglądarki.")

with st.form("application_settings_form"):
    st.subheader("Progi ostrzegawcze")
    threshold_columns = st.columns(2)
    with threshold_columns[0]:
        st.number_input(
            "Próg umiarkowanego ostrzeżenia (%)",
            min_value=0.0,
            max_value=100.0,
            step=1.0,
            key="settings_editor_warning_threshold_pct",
        )
    with threshold_columns[1]:
        st.number_input(
            "Próg wysokiego ostrzeżenia (%)",
            min_value=0.1,
            max_value=200.0,
            step=1.0,
            key="settings_editor_high_threshold_pct",
        )

    st.subheader("Porównywalność i wiarygodność rankingu")
    comparison_columns = st.columns(2)
    with comparison_columns[0]:
        st.number_input(
            "Minimalna liczba zleceń w grupie",
            min_value=1,
            max_value=100_000,
            step=1,
            key="settings_editor_min_group_observations",
        )
        st.number_input(
            "Minimalna liczba przewoźników w grupie",
            min_value=2,
            max_value=15,
            step=1,
            key="settings_editor_min_group_carriers",
        )
    with comparison_columns[1]:
        st.number_input(
            "Minimalna liczba zleceń przewoźnika",
            min_value=1,
            max_value=100_000,
            step=1,
            key="settings_editor_min_orders_per_carrier",
        )
        st.number_input(
            "Ranking ogólny: minimalna liczba grup przewoźnika",
            min_value=1,
            max_value=100_000,
            step=1,
            key="settings_editor_min_groups_per_carrier",
        )

    st.subheader("Wyświetlanie i domyślne filtry")
    display_columns = st.columns(2)
    with display_columns[0]:
        st.number_input(
            "Maksymalna liczba rekordów w tabelach",
            min_value=10,
            max_value=5_000,
            step=10,
            key="settings_editor_table_rows",
        )
        st.selectbox(
            "Domyślny kraj załadunku",
            (ALL_FILTER_VALUE, *sorted(COUNTRY_CITIES)),
            key="settings_editor_default_origin_country",
        )
        st.selectbox(
            "Domyślny kraj dostawy",
            (ALL_FILTER_VALUE, *sorted(COUNTRY_CITIES)),
            key="settings_editor_default_destination_country",
        )
    with display_columns[1]:
        st.number_input(
            "Miejsca dziesiętne — koszty (EUR)",
            min_value=0,
            max_value=4,
            step=1,
            key="settings_editor_currency_decimals",
        )
        st.number_input(
            "Miejsca dziesiętne — koszt/km",
            min_value=0,
            max_value=6,
            step=1,
            key="settings_editor_rate_decimals",
        )
        st.selectbox(
            "Domyślny rodzaj transportu",
            (ALL_FILTER_VALUE, "FTL", "LTL"),
            key="settings_editor_default_transport_type",
        )

    saved = st.form_submit_button("Zapisz ustawienia", type="primary")

if saved:
    candidate = {
        key: st.session_state[f"settings_editor_{key}"]
        for key in DEFAULT_SETTINGS
    }
    try:
        validated = validate_settings(candidate)
    except ValueError as error:
        st.error(f"Nie zapisano ustawień: {error}")
    else:
        st.session_state.update(validated)
        st.success(
            "Ustawienia zapisano w bieżącej sesji. Zmiana progów nie zmienia "
            "referencyjnych metryk na zbiorze testowym ani nie uruchamia treningu."
        )

st.button("Przywróć ustawienia domyślne", on_click=_reset_settings)

st.divider()
st.subheader("Informacje o aplikacji")
try:
    orders = load_transport_data()
except (OSError, ValueError, TypeError, KeyError, pd.errors.ParserError) as error:
    st.error(f"Nie można odczytać informacji o danych: {error}")
    st.stop()

info_columns = st.columns(4)
info_columns[0].metric("Wersja demonstracyjna", APP_VERSION)
info_columns[1].metric("Rekordy syntetyczne", f"{len(orders):,}".replace(",", " "))
info_columns[2].metric("Fikcyjni przewoźnicy", str(orders["carrier_id"].nunique()))

model_metrics = None
if MODEL_ARTIFACT_PATH.is_file():
    try:
        model_result = load_model(MODEL_ARTIFACT_PATH)
        model_metrics = model_result["metrics"]["Random Forest"]
    except (OSError, ValueError, TypeError, KeyError, EOFError, ImportError) as error:
        st.warning(f"Lokalny artefakt modelu nie jest dostępny: {error}")

info_columns[3].metric(
    "Model lokalny",
    "Dostępny" if model_metrics is not None else "Nieutworzony",
)
st.markdown(
    """
    - **Źródło danych:** lokalny generator syntetycznych zleceń; bez danych
      firmowych i poufnych stawek.
    - **Model AI:** RandomForestRegressor, trenowany wyłącznie na danych
      syntetycznych. Panel ustawień nie uruchamia jego trenowania.
    - **Ograniczenia:** prognozy i rankingi są demonstracyjne; nie stanowią
      ofert handlowych ani gwarancji stawek.
    """
)
if model_metrics is not None:
    st.caption(
        "Ostatnia zapisana ewaluacja lokalnego modelu (chronologiczny test): "
        f"MAE {model_metrics['MAE']:.2f} EUR · "
        f"RMSE {model_metrics['RMSE']:.2f} EUR · "
        f"R² {model_metrics['R2']:.4f} · "
        f"MAPE {model_metrics['MAPE_pct']:.2f}%."
    )
