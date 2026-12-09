import streamlit as st

from src.transport_analyzer.data.repository import load_transport_data


st.set_page_config(
    page_title="AI Transport Cost Analyzer",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("AI Transport Cost Analyzer")
st.subheader("Analiza kosztów transportu drogowego")

st.markdown(
    """
    Witamy w **AI Transport Cost Analyzer** — aplikacji do analizy kosztów
    transportu drogowego. Poniższy zestaw obejmuje wyłącznie dane syntetyczne;
    odległości są przybliżeniami i nie pochodzą z systemu trasowego.
    """
)
st.page_link(
    "pages/1_Pulpit.py",
    label="Otwórz pulpit analityczny",
    icon="📊",
)
st.page_link(
    "pages/2_Analiza_kosztow.py",
    label="Szczegółowa analiza kosztów",
    icon="📈",
)
st.page_link(
    "pages/3_Przewoznicy.py",
    label="Analiza i porównywanie przewoźników",
    icon="🚚",
)
st.page_link(
    "pages/4_Prognozowanie.py",
    label="Prognozowanie kosztów z AI",
    icon="🤖",
)
st.page_link(
    "pages/5_Anomalie.py",
    label="Wykrywanie potencjalnych anomalii",
    icon="🚨",
)
st.page_link(
    "pages/6_Symulator.py",
    label="Symulator kosztów i przewoźników",
    icon="🧮",
)
st.page_link(
    "pages/7_Raporty.py",
    label="Raporty i eksport Excel",
    icon="📑",
)
st.page_link(
    "pages/8_Ustawienia.py",
    label="Ustawienia aplikacji",
    icon="⚙️",
)

if st.button("Wygeneruj ponownie dane syntetyczne"):
    orders = load_transport_data(regenerate=True)
    st.success("Wygenerowano i zapisano nowy zestaw 5000 zleceń.")
else:
    orders = load_transport_data()

metric_columns = st.columns(4)
metric_columns[0].metric("Liczba zleceń", f"{len(orders):,}".replace(",", " "))
metric_columns[1].metric("Liczba przewoźników", str(orders["carrier_id"].nunique()))
metric_columns[2].metric(
    "Średni koszt transportu",
    f"{orders['transport_cost_eur'].mean():,.2f} EUR".replace(",", " "),
)
metric_columns[3].metric(
    "Wygenerowane anomalie",
    str(int(orders["is_anomaly"].sum())),
)

st.subheader("Pierwsze 20 zleceń")
st.dataframe(
    orders.head(20),
    width="stretch",
    hide_index=True,
    column_config={
        "order_id": st.column_config.TextColumn("ID zlecenia"),
        "transport_date": st.column_config.DateColumn(
            "Data transportu", format="YYYY-MM-DD"
        ),
        "carrier_id": st.column_config.TextColumn("ID przewoźnika"),
        "carrier_name": st.column_config.TextColumn("Przewoźnik"),
        "origin_country": st.column_config.TextColumn("Kraj załadunku"),
        "origin_city": st.column_config.TextColumn("Miasto załadunku"),
        "destination_country": st.column_config.TextColumn("Kraj rozładunku"),
        "destination_city": st.column_config.TextColumn("Miasto rozładunku"),
        "distance_km": st.column_config.NumberColumn(
            "Odległość (km)", format="%d km"
        ),
        "transport_type": st.column_config.TextColumn("Typ transportu"),
        "vehicle_type": st.column_config.TextColumn("Typ pojazdu"),
        "weight_kg": st.column_config.NumberColumn("Masa (kg)", format="%d kg"),
        "transport_cost_eur": st.column_config.NumberColumn(
            "Koszt (EUR)", format="€ %.2f"
        ),
        "cost_per_km": st.column_config.NumberColumn(
            "Koszt/km (EUR)", format="€ %.4f"
        ),
        "is_anomaly": st.column_config.CheckboxColumn("Anomalia cenowa"),
    },
)
