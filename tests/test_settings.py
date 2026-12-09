from __future__ import annotations

import pytest

from src.transport_analyzer.services.settings import (
    DEFAULT_SETTINGS,
    default_filter_values,
    get_session_settings,
    validate_settings,
)


def test_session_settings_keep_existing_defaults_and_persist_changes() -> None:
    state = {}
    settings = get_session_settings(state)

    assert settings == DEFAULT_SETTINGS
    state["warning_threshold_pct"] = 20.0
    assert get_session_settings(state)["warning_threshold_pct"] == 20.0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"warning_threshold_pct": 30, "high_threshold_pct": 20},
            "większy",
        ),
        ({"min_group_observations": 0}, "zakresie"),
        ({"min_group_carriers": 1}, "zakresie"),
        ({"table_rows": 5_001}, "zakresie"),
        ({"default_origin_country": "Atlantyda"}, "nieobsługiwany"),
        ({"currency_decimals": 2.5}, "całkowitą"),
    ],
)
def test_invalid_settings_are_rejected(
    changes: dict,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_settings({**DEFAULT_SETTINGS, **changes})


def test_default_filter_settings_resolve_all_and_selected_values() -> None:
    all_filters = default_filter_values(DEFAULT_SETTINGS)
    selected_filters = default_filter_values(
        {
            **DEFAULT_SETTINGS,
            "default_origin_country": "Polska",
            "default_destination_country": "Niemcy",
            "default_transport_type": "FTL",
        }
    )

    assert len(all_filters["origin_countries"]) == 10
    assert all_filters["transport_types"] == ["FTL", "LTL"]
    assert selected_filters == {
        "origin_countries": ["Polska"],
        "destination_countries": ["Niemcy"],
        "transport_types": ["FTL"],
    }
