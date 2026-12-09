from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.utils import get_column_letter

from src.transport_analyzer.analytics.carrier_analysis import (
    calculate_comparable_statistics,
    create_comparison_groups,
    estimate_potential_savings,
    rank_carriers,
)
from src.transport_analyzer.analytics.filters import filter_transport_data
from src.transport_analyzer.analytics.kpi import calculate_kpis
from src.transport_analyzer.ml.anomaly_detection import (
    analyze_transport_costs,
    build_test_detection_results,
)
from src.transport_analyzer.ml.forecasting import predict_cost
from src.transport_analyzer.services.settings import (
    DEFAULT_SETTINGS,
    validate_settings,
)


REPORT_SHEETS = (
    "Podsumowanie",
    "Transporty",
    "Przewoźnicy",
    "Anomalie",
    "Prognozowanie AI",
    "Potencjalne oszczędności",
    "Metodologia",
)

REPORT_FILTER_KEYS = (
    "date_range",
    "origin_countries",
    "destination_countries",
    "carrier_ids",
    "transport_types",
    "vehicle_types",
)

TRANSPORT_COLUMNS = (
    "order_id",
    "transport_date",
    "carrier_name",
    "origin_country",
    "origin_city",
    "destination_country",
    "destination_city",
    "distance_km",
    "transport_type",
    "vehicle_type",
    "weight_kg",
    "transport_cost_eur",
    "cost_per_km",
    "is_anomaly",
)

TRANSPORT_LABELS = {
    "order_id": "Numer zlecenia",
    "transport_date": "Data transportu",
    "carrier_name": "Przewoźnik",
    "origin_country": "Kraj załadunku",
    "origin_city": "Miejscowość załadunku",
    "destination_country": "Kraj dostawy",
    "destination_city": "Miejscowość dostawy",
    "distance_km": "Odległość (km)",
    "transport_type": "Rodzaj transportu",
    "vehicle_type": "Typ pojazdu",
    "weight_kg": "Masa ładunku (kg)",
    "transport_cost_eur": "Koszt transportu (EUR)",
    "cost_per_km": "Koszt/km (EUR)",
    "is_anomaly": "Anomalia generatora",
}

_HEADER_FILL = PatternFill("solid", fgColor="17365D")
_HEADER_FONT = Font(name="Aptos", color="FFFFFF", bold=True)
_WARNING_FILL = PatternFill("solid", fgColor="FCE4D6")
_HIGH_WARNING_FILL = PatternFill("solid", fgColor="F4CCCC")
_GENERATOR_FILL = PatternFill("solid", fgColor="FFF2CC")
_TEXT_FORMULA_PREFIXES = ("=", "+", "-", "@")
_CURRENCY_FORMAT = '€ #,##0.00;[Red]-€ #,##0.00'
_RATE_FORMAT = '€ #,##0.0000;[Red]-€ #,##0.0000'
_PERCENT_FORMAT = '0.00%;[Red]-0.00%'


def apply_report_filters(
    data: pd.DataFrame,
    *,
    date_range: Sequence[date | datetime | pd.Timestamp | None] | None = None,
    origin_countries: Sequence[str] | None = None,
    destination_countries: Sequence[str] | None = None,
    carrier_ids: Sequence[str] | None = None,
    transport_types: Sequence[str] | None = None,
    vehicle_types: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Applies the selected report filters together using the shared helper."""
    return filter_transport_data(
        data,
        date_range=date_range,
        origin_countries=origin_countries,
        destination_countries=destination_countries,
        carrier_ids=carrier_ids,
        transport_types=transport_types,
        vehicle_types=vehicle_types,
    )


def _selected_label(
    values: Sequence[str] | None,
    *,
    labels: Mapping[str, str] | None = None,
) -> str:
    if values is None:
        return "Wszystkie"
    if not values:
        return "Brak zaznaczonych wartości"
    return ", ".join(
        (labels or {}).get(str(value), str(value)) for value in values
    )


def _format_date_filter(
    date_range: Sequence[date | datetime | pd.Timestamp | None] | None,
) -> str:
    if date_range is None:
        return "Wszystkie"
    if len(date_range) == 1:
        start = date_range[0]
        end = start
    elif len(date_range) == 2:
        start, end = date_range
    else:
        raise ValueError("Zakres dat musi zawierać jedną lub dwie daty.")
    start_text = pd.Timestamp(start).strftime("%Y-%m-%d") if start else "od początku"
    end_text = pd.Timestamp(end).strftime("%Y-%m-%d") if end else "do końca"
    return f"{start_text} – {end_text}"


def _build_summary(
    orders: pd.DataFrame,
    filtered: pd.DataFrame,
    filters: Mapping[str, Any],
    generated_at: datetime,
) -> pd.DataFrame:
    kpis = calculate_kpis(filtered)
    if filtered.empty:
        actual_range = "Brak transportów"
    else:
        dates = pd.to_datetime(filtered["transport_date"])
        actual_range = (
            f"{dates.min():%Y-%m-%d} – {dates.max():%Y-%m-%d}"
        )

    carrier_names = (
        orders[["carrier_id", "carrier_name"]]
        .drop_duplicates()
        .set_index("carrier_id")["carrier_name"]
        .to_dict()
    )
    rows: list[tuple[str, Any]] = [
        ("Liczba transportów", kpis["transport_count"]),
        ("Łączny koszt transportu (EUR)", kpis["total_cost_eur"]),
        ("Średni koszt transportu (EUR)", kpis["average_cost_eur"]),
        ("Ważony koszt/km (EUR)", kpis["average_cost_per_km_eur"]),
        ("Liczba przewoźników", kpis["carrier_count"]),
        ("Anomalie oznaczone przez generator", kpis["anomaly_count"]),
        ("Zakres dat w danych po filtrach", actual_range),
        ("Wygenerowano", generated_at.strftime("%Y-%m-%d %H:%M:%S %Z")),
        ("Źródło danych", "Syntetyczne zlecenia z lokalnego repozytorium projektu"),
        ("Zastosowany filtr — zakres dat", _format_date_filter(filters.get("date_range"))),
        (
            "Zastosowany filtr — kraj załadunku",
            _selected_label(filters.get("origin_countries")),
        ),
        (
            "Zastosowany filtr — kraj dostawy",
            _selected_label(filters.get("destination_countries")),
        ),
        (
            "Zastosowany filtr — przewoźnik",
            _selected_label(filters.get("carrier_ids"), labels=carrier_names),
        ),
        (
            "Zastosowany filtr — rodzaj transportu",
            _selected_label(filters.get("transport_types")),
        ),
        (
            "Zastosowany filtr — typ pojazdu",
            _selected_label(filters.get("vehicle_types")),
        ),
    ]
    return pd.DataFrame(rows, columns=("Wskaźnik", "Wartość"))


def _build_carrier_sheet(
    filtered: pd.DataFrame,
    analysis_settings: Mapping[str, Any],
) -> pd.DataFrame:
    grouped = create_comparison_groups(
        filtered,
        include_anomalies=False,
        min_group_observations=analysis_settings["min_group_observations"],
        min_group_carriers=analysis_settings["min_group_carriers"],
    )
    statistics = calculate_comparable_statistics(grouped)
    ranking = rank_carriers(
        grouped,
        statistics,
        min_orders_per_carrier=analysis_settings["min_orders_per_carrier"],
        min_comparable_groups=analysis_settings["min_groups_per_carrier"],
    )
    if ranking.empty:
        return pd.DataFrame(
            columns=(
                "Pozycja w rankingu",
                "Przewoźnik",
                "Liczba porównywalnych zleceń",
                "Średni koszt transportu (EUR)",
                "Ważony koszt/km (EUR)",
                "Odchylenie mediany od grupy referencyjnej",
                "Odchylenie ważonego kosztu/km",
                "Ograniczenia porównania",
            )
        )

    result = ranking.copy()
    result["Ograniczenia porównania"] = np.where(
        result["is_reliable"],
        "Spełnia progi obserwacji i porównywalnych grup.",
        (
            "Bez pozycji rankingowej: wymagane co najmniej "
            f"{analysis_settings['min_orders_per_carrier']} zlecenia i "
            f"{analysis_settings['min_groups_per_carrier']} porównywalne grupy."
        ),
    )
    result = result.rename(
        columns={
            "rank_position": "Pozycja w rankingu",
            "carrier_name": "Przewoźnik",
            "comparable_order_count": "Liczba porównywalnych zleceń",
            "average_cost_eur": "Średni koszt transportu (EUR)",
            "weighted_cost_per_km_eur": "Ważony koszt/km (EUR)",
            "median_deviation_pct": "Odchylenie mediany od grupy referencyjnej",
            "weighted_cost_per_km_deviation_pct": (
                "Odchylenie ważonego koszt/km"
            ),
        }
    )
    result["Odchylenie mediany od grupy referencyjnej"] /= 100
    result["Odchylenie ważonego koszt/km"] /= 100
    return result.loc[
        :,
        [
            "Pozycja w rankingu",
            "Przewoźnik",
            "Liczba porównywalnych zleceń",
            "Średni koszt transportu (EUR)",
            "Ważony koszt/km (EUR)",
            "Odchylenie mediany od grupy referencyjnej",
            "Odchylenie ważonego koszt/km",
            "Ograniczenia porównania",
        ],
    ]


def _build_savings_sheet(
    filtered: pd.DataFrame,
    analysis_settings: Mapping[str, Any],
) -> pd.DataFrame:
    grouped = create_comparison_groups(
        filtered,
        include_anomalies=False,
        min_group_observations=analysis_settings["min_group_observations"],
        min_group_carriers=analysis_settings["min_group_carriers"],
    )
    savings = estimate_potential_savings(grouped)
    columns = (
        "Przewoźnik",
        "Liczba kwalifikujących się zleceń",
        "Koszt rzeczywisty (EUR)",
        "Koszt referencyjny (EUR)",
        "Potencjalna oszczędność (EUR)",
        "Udział oszczędności w koszcie rzeczywistym",
    )
    if savings.empty:
        return pd.DataFrame(columns=columns)

    summary = (
        savings.groupby(["carrier_id", "carrier_name"], as_index=False)
        .agg(
            qualifying_orders=("order_id", "nunique"),
            actual_cost_eur=("transport_cost_eur", "sum"),
            reference_cost_eur=("reference_cost_eur", "sum"),
            potential_savings_eur=("potential_savings_eur", "sum"),
        )
    )
    summary["savings_share"] = (
        summary["potential_savings_eur"] / summary["actual_cost_eur"]
    )
    summary = summary.rename(
        columns={
            "carrier_name": "Przewoźnik",
            "qualifying_orders": "Liczba kwalifikujących się zleceń",
            "actual_cost_eur": "Koszt rzeczywisty (EUR)",
            "reference_cost_eur": "Koszt referencyjny (EUR)",
            "potential_savings_eur": "Potencjalna oszczędność (EUR)",
            "savings_share": "Udział oszczędności w koszcie rzeczywistym",
        }
    )
    summary["Udział oszczędności w koszcie rzeczywistym"] = summary[
        "Udział oszczędności w koszcie rzeczywistym"
    ].astype(float)
    return summary.loc[:, columns]


def _model_name(model: Any) -> str:
    if hasattr(model, "named_steps") and "regressor" in model.named_steps:
        model = model.named_steps["regressor"]
    return type(model).__name__


def _build_forecasting_sheet(forecasting_result: Mapping[str, Any]) -> pd.DataFrame:
    metrics_by_model = forecasting_result.get("metrics")
    if not isinstance(metrics_by_model, Mapping) or not metrics_by_model:
        raise ValueError("Brak metryk modelu z istniejącej ewaluacji.")

    rows = []
    model_objects = {
        "Random Forest": forecasting_result.get("model"),
        "Model bazowy": forecasting_result.get("baseline_model"),
    }
    for label, metrics in metrics_by_model.items():
        if not isinstance(metrics, Mapping):
            raise ValueError(f"Nieprawidłowe metryki dla modelu {label}.")
        model_object = model_objects.get(label)
        algorithm = _model_name(model_object) if model_object is not None else str(label)
        mape = metrics.get("MAPE_pct")
        rows.append(
            {
                "Model": str(label),
                "Algorytm": algorithm,
                "Rekordy treningowe": int(forecasting_result["training_rows"]),
                "Rekordy testowe": int(forecasting_result["test_rows"]),
                "MAE (EUR)": metrics.get("MAE"),
                "RMSE (EUR)": metrics.get("RMSE"),
                "R²": metrics.get("R2"),
                "MAPE": None if mape is None else float(mape) / 100,
                "Zakres oceny": "Niezależny chronologiczny zbiór testowy",
            }
        )
    return pd.DataFrame(rows)


def _build_anomaly_sheet(
    orders: pd.DataFrame,
    filtered: pd.DataFrame,
    forecasting_result: Mapping[str, Any],
    analysis_settings: Mapping[str, Any],
) -> pd.DataFrame:
    test_results = build_test_detection_results(
        orders,
        dict(forecasting_result),
        warning_threshold_pct=analysis_settings["warning_threshold_pct"],
        high_threshold_pct=analysis_settings["high_threshold_pct"],
    )
    selected_ids = set(filtered["order_id"])
    test_subset = test_results.loc[test_results["order_id"].isin(selected_ids)].copy()
    test_subset["Zakres oceny"] = "Niezależna ewaluacja testowa"

    test_ids = set(test_results["order_id"])
    diagnostic_orders = filtered.loc[~filtered["order_id"].isin(test_ids)].copy()
    if diagnostic_orders.empty:
        diagnostic_subset = test_subset.iloc[0:0].copy()
    else:
        diagnostic_predictions = predict_cost(
            dict(forecasting_result),
            diagnostic_orders,
        )
        diagnostic_subset = analyze_transport_costs(
            diagnostic_orders,
            diagnostic_predictions,
            warning_threshold_pct=analysis_settings["warning_threshold_pct"],
            high_threshold_pct=analysis_settings["high_threshold_pct"],
        )
        diagnostic_subset["Zakres oceny"] = (
            "Diagnostycznie — poza niezależnym zbiorem testowym"
        )

    results = pd.concat(
        [test_subset, diagnostic_subset],
        ignore_index=True,
        sort=False,
    )
    display_columns = (
        "order_id",
        "carrier_name",
        "transport_date",
        "transport_cost_eur",
        "predicted_cost_eur",
        "deviation_eur",
        "deviation_pct",
        "warning_level",
        "is_detected",
        "is_anomaly",
        "Zakres oceny",
    )
    results = results.reindex(columns=display_columns).rename(
        columns={
            "order_id": "Numer zlecenia",
            "carrier_name": "Przewoźnik",
            "transport_date": "Data transportu",
            "transport_cost_eur": "Koszt rzeczywisty (EUR)",
            "predicted_cost_eur": "Prognoza AI (EUR)",
            "deviation_eur": "Odchylenie (EUR)",
            "deviation_pct": "Odchylenie",
            "warning_level": "Poziom ostrzeżenia AI",
            "is_detected": "Ostrzeżenie AI",
            "is_anomaly": "Oznaczenie anomalii generatora",
        }
    )
    results["Odchylenie"] = pd.to_numeric(
        results["Odchylenie"], errors="coerce"
    ) / 100
    return results


def _build_methodology_sheet(
    analysis_settings: Mapping[str, Any],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            (
                "Źródło danych",
                "5000 syntetycznych zleceń transportowych i 15 fikcyjnych przewoźników "
                "generowanych lokalnie. Dane nie pochodzą z rzeczywistych firm.",
            ),
            (
                "Generator",
                "Generator projektu tworzy zależności kosztu od dystansu, typu transportu, "
                "pojazdu, masy, kierunku, sezonu i przewoźnika. Około 5% rekordów ma "
                "kontrolowane oznaczenie anomalii.",
            ),
            (
                "Koszt/km",
                "Koszt transportu podzielony przez odległość. W KPI jest to wskaźnik "
                "ważony: suma kosztów / suma kilometrów.",
            ),
            (
                "Porównywanie przewoźników",
                f"Korzysta z istniejącego modułu carrier_analysis: kierunek, typ transportu, "
                f"pojazd, przedział dystansu, wykorzystanie ładowności i rok. Grupa wymaga "
                f"min. {analysis_settings['min_group_observations']} zleceń oraz "
                f"{analysis_settings['min_group_carriers']} przewoźników. Ranking wymaga co najmniej "
                f"{analysis_settings['min_orders_per_carrier']} zleceń przewoźnika w "
                f"{analysis_settings['min_groups_per_carrier']} grupach. Anomalie generatora "
                "są wyłączone z porównań i oszczędności.",
            ),
            (
                "Prognozowanie AI",
                "Istniejący RandomForestRegressor i model bazowy są porównywane na "
                "chronologicznym, niezależnym zbiorze testowym. W raporcie zamieszczane "
                "są metryki z bieżącej ewaluacji modelu.",
            ),
            (
                "Wykrywanie anomalii",
                "Moduł anomaly_detection porównuje koszt rzeczywisty z prognozą AI. "
                f"Progi demonstracyjne tej sesji: >{analysis_settings['warning_threshold_pct']:g}% "
                f"— ostrzeżenie umiarkowane, >{analysis_settings['high_threshold_pct']:g}% "
                "— wysokie. Referencyjne metryki testowe pozostają niezmienione. "
                "Oznaczenie generatora i ostrzeżenie AI są oddzielnymi polami.",
            ),
            (
                "Zakres oceny anomalii",
                "Rekordy końcowego testu korzystają z niezależnych prognoz testowych. "
                "Rekordy spoza testu mają wyłącznie charakter diagnostyczny i nie służą "
                "do raportowania niezależnej skuteczności.",
            ),
            (
                "Ograniczenia prognoz",
                "Model jest trenowany wyłącznie na danych syntetycznych. Nie uwzględnia "
                "wszystkich warunków handlowych, dostępności, dopłat ani rzeczywistych "
                "tras; prognoza nie jest cennikiem ani formalnym przedziałem ufności.",
            ),
            (
                "Oszczędności i rekomendacje",
                "Potencjalne oszczędności są liczone tylko w porównywalnych grupach "
                "z użyciem mediany stawek przewoźników referencyjnych. Nie gwarantują "
                "dostępności ani ceny oferty i nie należy ich traktować jako gwarantowanej "
                "korzyści.",
            ),
            (
                "Ważna informacja",
                "Dane i wyniki mają charakter demonstracyjny i nie stanowią "
                "rzeczywistych ofert transportowych.",
            ),
        ],
        columns=("Temat", "Opis"),
    )


def build_report_sheets(
    orders: pd.DataFrame,
    forecasting_result: Mapping[str, Any] | None = None,
    *,
    selected_sheets: Iterable[str] = REPORT_SHEETS,
    filters: Mapping[str, Any] | None = None,
    analysis_settings: Mapping[str, Any] | None = None,
    generated_at: datetime | None = None,
) -> dict[str, pd.DataFrame]:
    """Builds selected report sheets from filtered source rows and existing analyses."""
    selected = tuple(dict.fromkeys(selected_sheets))
    invalid_sheets = [name for name in selected if name not in REPORT_SHEETS]
    if invalid_sheets:
        raise ValueError("Nieznane arkusze raportu: " + ", ".join(invalid_sheets))
    if not selected:
        raise ValueError("Wybierz co najmniej jeden arkusz raportu.")

    filter_values = dict(filters or {})
    unknown_filters = set(filter_values) - set(REPORT_FILTER_KEYS)
    if unknown_filters:
        raise ValueError(
            "Nieznane filtry raportu: " + ", ".join(sorted(unknown_filters))
        )
    filtered = apply_report_filters(orders, **filter_values)
    active_settings = validate_settings(
        {**DEFAULT_SETTINGS, **dict(analysis_settings or {})}
    )
    generated = generated_at or datetime.now().astimezone()
    needs_model = {"Anomalie", "Prognozowanie AI"}.intersection(selected)
    if needs_model and forecasting_result is None:
        raise ValueError(
            "Wybrane arkusze wymagają wyników istniejącej ewaluacji modelu."
        )

    builders = {
        "Podsumowanie": lambda: _build_summary(
            orders, filtered, filter_values, generated
        ),
        "Transporty": lambda: filtered.loc[:, TRANSPORT_COLUMNS]
        .rename(columns=TRANSPORT_LABELS)
        .reset_index(drop=True),
        "Przewoźnicy": lambda: _build_carrier_sheet(
            filtered, active_settings
        ),
        "Anomalie": lambda: _build_anomaly_sheet(
            orders,
            filtered,
            forecasting_result,  # type: ignore[arg-type]
            active_settings,
        ),
        "Prognozowanie AI": lambda: _build_forecasting_sheet(
            forecasting_result  # type: ignore[arg-type]
        ),
        "Potencjalne oszczędności": lambda: _build_savings_sheet(
            filtered, active_settings
        ),
        "Metodologia": lambda: _build_methodology_sheet(active_settings),
    }
    return {name: builders[name]() for name in selected}


def _make_text_safe(value: str) -> str:
    trimmed = value.lstrip(" \t\r\n\ufeff")
    if trimmed.startswith(_TEXT_FORMULA_PREFIXES):
        return "'" + value
    return value


def _excel_number_format(sheet_name: str, column_name: str) -> str | None:
    if column_name in {
        "Ważony koszt/km (EUR)",
        "Koszt/km (EUR)",
    }:
        return _RATE_FORMAT
    if column_name in {
        "Łączny koszt transportu (EUR)",
        "Średni koszt transportu (EUR)",
        "Koszt transportu (EUR)",
        "Średni koszt transportu (EUR)",
        "Koszt rzeczywisty (EUR)",
        "Koszt referencyjny (EUR)",
        "Potencjalna oszczędność (EUR)",
        "MAE (EUR)",
        "RMSE (EUR)",
        "Prognoza AI (EUR)",
        "Odchylenie (EUR)",
    }:
        return _CURRENCY_FORMAT
    if column_name in {
        "Odchylenie mediany od grupy referencyjnej",
        "Odchylenie ważonego koszt/km",
        "Udział oszczędności w koszcie rzeczywistym",
        "Odchylenie",
        "MAPE",
    }:
        return _PERCENT_FORMAT
    if column_name == "Data transportu":
        return "yyyy-mm-dd"
    return None


def _format_workbook(workbook: Any) -> None:
    for sheet_index, worksheet in enumerate(workbook.worksheets, start=1):
        worksheet.sheet_view.showGridLines = False
        worksheet.freeze_panes = "A2"
        worksheet.sheet_properties.tabColor = "1F4E78"
        if worksheet.max_column:
            worksheet.auto_filter.ref = (
                f"A1:{get_column_letter(worksheet.max_column)}"
                f"{max(worksheet.max_row, 1)}"
            )

        for cell in worksheet[1]:
            cell.fill = _HEADER_FILL
            cell.font = _HEADER_FONT
            cell.alignment = Alignment(vertical="center", wrap_text=True)
        worksheet.row_dimensions[1].height = 30

        if worksheet.max_row > 1 and worksheet.max_column > 0:
            table = Table(
                displayName=f"ReportTable{sheet_index}",
                ref=(
                    f"A1:{get_column_letter(worksheet.max_column)}"
                    f"{worksheet.max_row}"
                ),
            )
            table.tableStyleInfo = TableStyleInfo(
                name="TableStyleMedium2",
                showFirstColumn=False,
                showLastColumn=False,
                showRowStripes=True,
                showColumnStripes=False,
            )
            worksheet.add_table(table)

        for row in worksheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(
                    vertical="top",
                    wrap_text=(
                        worksheet.title == "Metodologia"
                        and worksheet.cell(1, cell.column).value == "Opis"
                    ),
                )
                column_name = (
                    worksheet.cell(cell.row, 1).value
                    if worksheet.title == "Podsumowanie" and cell.column == 2
                    else worksheet.cell(1, cell.column).value
                )
                number_format = _excel_number_format(
                    worksheet.title,
                    column_name,
                )
                if number_format:
                    cell.number_format = number_format
                if isinstance(cell.value, str):
                    safe_value = _make_text_safe(cell.value)
                    if safe_value != cell.value:
                        cell.value = safe_value
                        cell.data_type = "s"

        if worksheet.title == "Metodologia":
            description_column = next(
                (
                    cell.column
                    for cell in worksheet[1]
                    if cell.value == "Opis"
                ),
                None,
            )
            if description_column:
                for row_number in range(2, worksheet.max_row + 1):
                    description = worksheet.cell(
                        row_number, description_column
                    ).value
                    if description is not None:
                        line_count = max(1, (len(str(description)) + 47) // 48)
                        worksheet.row_dimensions[row_number].height = min(
                            line_count * 15,
                            120,
                        )

        if worksheet.title == "Anomalie":
            header_positions = {
                cell.value: cell.column for cell in worksheet[1]
            }
            warning_column = header_positions.get("Poziom ostrzeżenia AI")
            generator_column = header_positions.get(
                "Oznaczenie anomalii generatora"
            )
            for row_number in range(2, worksheet.max_row + 1):
                if warning_column:
                    warning_cell = worksheet.cell(row_number, warning_column)
                    if warning_cell.value == "Wysokie ostrzeżenie":
                        warning_cell.fill = _HIGH_WARNING_FILL
                    elif warning_cell.value == "Umiarkowane ostrzeżenie":
                        warning_cell.fill = _WARNING_FILL
                if generator_column and worksheet.cell(
                    row_number, generator_column
                ).value:
                    worksheet.cell(row_number, generator_column).fill = _GENERATOR_FILL

        for column_index in range(1, worksheet.max_column + 1):
            cells = list(
                worksheet.iter_rows(
                    min_col=column_index,
                    max_col=column_index,
                    values_only=True,
                )
            )
            maximum_length = max(
                (
                    len(str(row[0]))
                    for row in cells
                    if row[0] is not None
                ),
                default=0,
            )
            worksheet.column_dimensions[get_column_letter(column_index)].width = min(
                max(maximum_length + 2, 12),
                48,
            )


def generate_excel_report(
    sheets: Mapping[str, pd.DataFrame],
) -> bytes:
    """Creates a styled XLSX in memory and neutralizes Excel formula-like text."""
    if not sheets:
        raise ValueError("Nie można wygenerować pustego skoroszytu.")
    invalid_sheets = [name for name in sheets if name not in REPORT_SHEETS]
    if invalid_sheets:
        raise ValueError("Nieznane arkusze raportu: " + ", ".join(invalid_sheets))

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet_name, data in sheets.items():
            if not isinstance(data, pd.DataFrame):
                raise TypeError(f"Arkusz {sheet_name} musi być ramką pandas.")
            data.to_excel(writer, sheet_name=sheet_name, index=False)

    output.seek(0)
    workbook = load_workbook(output)
    _format_workbook(workbook)
    workbook.properties.creator = "AI Transport Cost Analyzer"
    workbook.properties.title = "Raport kosztów transportu"
    workbook.properties.subject = "Analiza syntetycznych danych transportowych"
    output = BytesIO()
    workbook.save(output)
    return output.getvalue()
