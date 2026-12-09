from __future__ import annotations

from datetime import datetime
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from src.transport_analyzer.analytics.carrier_analysis import (
    calculate_comparable_statistics,
    create_comparison_groups,
    estimate_potential_savings,
    rank_carriers,
)
from src.transport_analyzer.data.schemas import REQUIRED_COLUMNS
from src.transport_analyzer.ml.forecasting import (
    calculate_metrics,
    chronological_split,
    dataset_fingerprint,
)
from src.transport_analyzer.services.report_export import (
    REPORT_SHEETS,
    apply_report_filters,
    build_report_sheets,
    generate_excel_report,
)


class FixedModel:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.full(len(features), self.value, dtype=float)


@pytest.fixture
def report_orders() -> pd.DataFrame:
    rows = []
    carrier_prices = {
        "CAR-001": ("Przewoźnik 01", 300.0),
        "CAR-002": ("Przewoźnik 02", 350.0),
        "CAR-003": ("Przewoźnik 03", 400.0),
    }
    for index in range(30):
        carrier_id = f"CAR-{index % 3 + 1:03d}"
        carrier_name, base_cost = carrier_prices[carrier_id]
        distance = 350 if index % 2 == 0 else 550
        cost = base_cost + (index // 3) * 2 + distance * 0.1
        rows.append(
            {
                "order_id": f"ORD-{index:04d}",
                "transport_date": pd.Timestamp("2025-01-01")
                + pd.Timedelta(days=index),
                "carrier_id": carrier_id,
                "carrier_name": carrier_name,
                "origin_country": "Polska",
                "origin_city": "Warszawa",
                "destination_country": "Niemcy",
                "destination_city": "Berlin",
                "distance_km": distance,
                "transport_type": "FTL",
                "vehicle_type": "Zestaw plandeka 24 t",
                "weight_kg": 10_000,
                "transport_cost_eur": cost,
                "cost_per_km": cost / distance,
                "is_anomaly": index % 10 == 0,
            }
        )
    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


@pytest.fixture
def forecast_result(report_orders: pd.DataFrame) -> dict:
    split = chronological_split(report_orders)
    test_predictions = np.full(len(split.y_test), 350.0)
    baseline_predictions = np.full(len(split.y_test), 380.0)
    return {
        "model": FixedModel(350.0),
        "baseline_model": FixedModel(380.0),
        "data_fingerprint": dataset_fingerprint(report_orders),
        "test_start_date": split.test_start_date.isoformat(),
        "test_rows": len(split.y_test),
        "test_dates": split.test_dates.astype(str).to_numpy(),
        "test_actual": split.y_test.to_numpy(),
        "test_predictions": test_predictions,
        "metrics": {
            "Random Forest": calculate_metrics(split.y_test, test_predictions),
            "Model bazowy": calculate_metrics(split.y_test, baseline_predictions),
        },
        "training_rows": len(split.y_train),
        "residual_lower_quantile": -30.0,
        "residual_upper_quantile": 40.0,
    }


def test_report_contains_selected_sheets_and_expected_headers(
    report_orders: pd.DataFrame,
    forecast_result: dict,
) -> None:
    sheets = build_report_sheets(
        report_orders,
        forecast_result,
        generated_at=datetime(2026, 12, 9, 12, 0),
    )

    assert tuple(sheets) == REPORT_SHEETS
    assert tuple(sheets["Transporty"].columns) == (
        "Numer zlecenia",
        "Data transportu",
        "Przewoźnik",
        "Kraj załadunku",
        "Miejscowość załadunku",
        "Kraj dostawy",
        "Miejscowość dostawy",
        "Odległość (km)",
        "Rodzaj transportu",
        "Typ pojazdu",
        "Masa ładunku (kg)",
        "Koszt transportu (EUR)",
        "Koszt/km (EUR)",
        "Anomalia generatora",
    )
    assert "Oznaczenie anomalii generatora" in sheets["Anomalie"].columns
    assert "Ostrzeżenie AI" in sheets["Anomalie"].columns
    assert set(sheets["Prognozowanie AI"]["Model"]) == {
        "Random Forest",
        "Model bazowy",
    }
    assert sheets["Transporty"].shape[0] == len(report_orders)


def test_report_filters_are_combined_and_kpis_match_filtered_rows(
    report_orders: pd.DataFrame,
    forecast_result: dict,
) -> None:
    filters = {
        "date_range": (pd.Timestamp("2025-01-04"), pd.Timestamp("2025-01-20")),
        "origin_countries": ["Polska"],
        "destination_countries": ["Niemcy"],
        "carrier_ids": ["CAR-001"],
        "transport_types": ["FTL"],
        "vehicle_types": ["Zestaw plandeka 24 t"],
    }
    filtered = apply_report_filters(report_orders, **filters)
    sheets = build_report_sheets(
        report_orders,
        forecast_result,
        selected_sheets=("Podsumowanie", "Transporty"),
        filters=filters,
    )
    summary = dict(
        zip(sheets["Podsumowanie"]["Wskaźnik"], sheets["Podsumowanie"]["Wartość"])
    )

    assert not filtered.empty
    assert sheets["Transporty"]["Numer zlecenia"].tolist() == filtered[
        "order_id"
    ].tolist()
    assert summary["Liczba transportów"] == len(filtered)
    assert summary["Łączny koszt transportu (EUR)"] == pytest.approx(
        filtered["transport_cost_eur"].sum()
    )
    assert summary["Liczba przewoźników"] == 1
    assert summary["Zastosowany filtr — przewoźnik"] == "Przewoźnik 01"
    assert set(filtered["carrier_id"]) == {"CAR-001"}
    assert set(filtered["origin_country"]) == {"Polska"}
    assert set(filtered["destination_country"]) == {"Niemcy"}


def test_carrier_and_savings_sheets_reuse_existing_analytics(
    report_orders: pd.DataFrame,
    forecast_result: dict,
) -> None:
    sheets = build_report_sheets(
        report_orders,
        forecast_result,
        selected_sheets=("Przewoźnicy", "Potencjalne oszczędności"),
    )
    groups = create_comparison_groups(report_orders, include_anomalies=False)
    statistics = calculate_comparable_statistics(groups)
    ranking = rank_carriers(groups, statistics)
    expected_savings = estimate_potential_savings(groups)
    carrier_sheet = sheets["Przewoźnicy"]
    savings_sheet = sheets["Potencjalne oszczędności"]

    assert set(carrier_sheet["Pozycja w rankingu"].dropna()) == set(
        ranking["rank_position"].dropna()
    )
    first_ranked = ranking.loc[ranking["rank_position"] == 1].iloc[0]
    exported_first = carrier_sheet.loc[
        carrier_sheet["Pozycja w rankingu"] == 1
    ].iloc[0]
    assert exported_first["Przewoźnik"] == first_ranked["carrier_name"]
    assert exported_first["Liczba porównywalnych zleceń"] == (
        first_ranked["comparable_order_count"]
    )
    assert savings_sheet["Liczba kwalifikujących się zleceń"].sum() == len(
        expected_savings
    )
    assert savings_sheet["Potencjalna oszczędność (EUR)"].sum() == pytest.approx(
        expected_savings["potential_savings_eur"].sum()
    )
    assert not report_orders.loc[
        report_orders["is_anomaly"], "order_id"
    ].isin(
        groups.loc[groups["is_comparable"], "order_id"]
    ).any()


def test_report_uses_session_thresholds_for_analysis_without_changing_model_metrics(
    report_orders: pd.DataFrame,
    forecast_result: dict,
) -> None:
    sheets = build_report_sheets(
        report_orders,
        forecast_result,
        selected_sheets=("Anomalie", "Przewoźnicy", "Metodologia"),
        analysis_settings={
            "warning_threshold_pct": 100.0,
            "high_threshold_pct": 150.0,
            "min_group_observations": 100,
        },
    )

    assert sheets["Przewoźnicy"]["Pozycja w rankingu"].isna().all()
    assert not sheets["Anomalie"]["Poziom ostrzeżenia AI"].isin(
        ["Umiarkowane ostrzeżenie", "Wysokie ostrzeżenie"]
    ).any()
    methodology = dict(
        zip(sheets["Metodologia"]["Temat"], sheets["Metodologia"]["Opis"])
    )
    assert ">100% — ostrzeżenie umiarkowane" in methodology["Wykrywanie anomalii"]


def test_xlsx_formatting_currency_percent_filters_and_freeze_panes(
    report_orders: pd.DataFrame,
    forecast_result: dict,
) -> None:
    sheets = build_report_sheets(report_orders, forecast_result)
    workbook = load_workbook(BytesIO(generate_excel_report(sheets)))

    assert workbook.sheetnames == list(REPORT_SHEETS)
    summary = workbook["Podsumowanie"]
    assert summary.freeze_panes == "A2"
    assert summary.auto_filter.ref.startswith("A1:")
    assert summary["B3"].number_format.startswith("€")

    transport = workbook["Transporty"]
    assert transport["B2"].number_format == "yyyy-mm-dd"

    carrier = workbook["Przewoźnicy"]
    carrier_headers = {cell.value: cell.column for cell in carrier[1]}
    percent_cell = carrier.cell(
        2,
        carrier_headers["Odchylenie mediany od grupy referencyjnej"],
    )
    assert "%" in percent_cell.number_format

    forecast = workbook["Prognozowanie AI"]
    forecast_headers = {cell.value: cell.column for cell in forecast[1]}
    mape_cell = forecast.cell(2, forecast_headers["MAPE"])
    assert "%" in mape_cell.number_format
    assert all(
        workbook[sheet_name].freeze_panes == "A2"
        for sheet_name in workbook.sheetnames
    )
    assert all(
        len(workbook[sheet_name].tables) == 1
        for sheet_name in workbook.sheetnames
        if workbook[sheet_name].max_row > 1
    )
    anomaly_sheet = workbook["Anomalie"]
    anomaly_headers = {cell.value: cell.column for cell in anomaly_sheet[1]}
    warning_column = anomaly_headers["Poziom ostrzeżenia AI"]
    warning_fills = {
        anomaly_sheet.cell(row_number, warning_column).fill.fgColor.rgb
        for row_number in range(2, anomaly_sheet.max_row + 1)
        if anomaly_sheet.cell(row_number, warning_column).value
        in {"Umiarkowane ostrzeżenie", "Wysokie ostrzeżenie"}
    }
    assert warning_fills

    for worksheet in workbook.worksheets:
        for row in worksheet.iter_rows():
            for cell in row:
                if isinstance(cell.value, float):
                    assert np.isfinite(cell.value)


def test_empty_filter_results_still_produce_valid_workbook(
    report_orders: pd.DataFrame,
    forecast_result: dict,
) -> None:
    sheets = build_report_sheets(
        report_orders,
        forecast_result,
        filters={"origin_countries": ["Szwecja"]},
    )
    summary = dict(
        zip(sheets["Podsumowanie"]["Wskaźnik"], sheets["Podsumowanie"]["Wartość"])
    )
    workbook = load_workbook(BytesIO(generate_excel_report(sheets)))

    assert summary["Liczba transportów"] == 0
    assert summary["Łączny koszt transportu (EUR)"] == 0
    assert sheets["Transporty"].empty
    assert workbook["Transporty"].max_row == 1
    assert workbook.sheetnames == list(REPORT_SHEETS)
    assert sheets["Przewoźnicy"].empty
    assert sheets["Potencjalne oszczędności"].empty


def test_anomaly_sheet_separates_generator_labels_and_test_scope(
    report_orders: pd.DataFrame,
    forecast_result: dict,
) -> None:
    anomalies = build_report_sheets(
        report_orders,
        forecast_result,
        selected_sheets=("Anomalie",),
    )["Anomalie"]

    assert len(anomalies) == len(report_orders)
    assert set(anomalies["Zakres oceny"]) == {
        "Niezależna ewaluacja testowa",
        "Diagnostycznie — poza niezależnym zbiorem testowym",
    }
    assert anomalies["Ostrzeżenie AI"].dtype == bool
    assert anomalies["Oznaczenie anomalii generatora"].dtype == bool
    assert anomalies["Ostrzeżenie AI"].equals(
        anomalies["Poziom ostrzeżenia AI"].ne("Brak ostrzeżenia")
    )
    assert anomalies["Oznaczenie anomalii generatora"].sum() == int(
        report_orders["is_anomaly"].sum()
    )


def test_excel_formula_like_text_is_exported_as_plain_text(
    report_orders: pd.DataFrame,
) -> None:
    malicious_text = '=HYPERLINK("https://example.invalid","open")'
    modified = report_orders.copy()
    modified.loc[0, "carrier_name"] = malicious_text
    sheets = build_report_sheets(
        modified,
        selected_sheets=("Transporty",),
    )
    workbook = load_workbook(BytesIO(generate_excel_report(sheets)), data_only=False)
    text_cell = workbook["Transporty"]["C2"]

    assert text_cell.data_type == "s"
    assert text_cell.value == "'" + malicious_text
    assert not any(
        cell.data_type == "f"
        for worksheet in workbook.worksheets
        for row in worksheet.iter_rows()
        for cell in row
    )


def test_unknown_sheets_and_missing_model_results_are_rejected(
    report_orders: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="Nieznane arkusze"):
        build_report_sheets(
            report_orders,
            selected_sheets=("Nieznany",),
        )
    with pytest.raises(ValueError, match="wymagają wyników"):
        build_report_sheets(
            report_orders,
            selected_sheets=("Prognozowanie AI",),
        )
    with pytest.raises(ValueError, match="co najmniej jeden arkusz"):
        build_report_sheets(report_orders, selected_sheets=())


def test_empty_workbook_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="pustego skoroszytu"):
        generate_excel_report({})
