import pandas as pd

from src.transport_analyzer.data.repository import (
    load_transport_data,
    save_transport_data,
)


def test_repository_saves_loads_and_regenerates_csv(tmp_path) -> None:
    csv_path = tmp_path / "synthetic" / "orders.csv"

    first_data = load_transport_data(csv_path)
    loaded_data = load_transport_data(csv_path)
    regenerated_data = load_transport_data(csv_path, regenerate=True)

    assert csv_path.is_file()
    assert first_data.equals(loaded_data)
    assert first_data.equals(regenerated_data)


def test_save_transport_data_creates_parent_directory(tmp_path) -> None:
    data = load_transport_data(tmp_path / "source.csv")
    output_path = save_transport_data(data, tmp_path / "nested" / "orders.csv")

    assert output_path.is_file()
    assert len(pd.read_csv(output_path)) == 5_000
