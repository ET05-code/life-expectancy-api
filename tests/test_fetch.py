import io
import zipfile

import pandas as pd
import pytest

import fetch_data

YEARS = [str(y) for y in range(1998, 2026)]


def make_indicator_csv(rows):
    """Build text shaped like the World Bank's indicator file.

    rows: list of (country_name, country_code, {year: value}).
    """
    lines = [
        '"Data Source","World Development Indicators",',
        "",
        '"Last Updated Date","2025-01-01",',
        "",
        '"Country Name","Country Code","Indicator Name","Indicator Code",'
        + ",".join(f'"{y}"' for y in YEARS)
        + ",",
    ]
    for name, code, values in rows:
        cells = ",".join(str(values.get(int(y), "")) for y in YEARS)
        lines.append(f'"{name}","{code}","Some indicator","X.Y",{cells},')
    return "\n".join(lines)


def make_country_csv(countries):
    """countries: list of (code, region, table_name). Empty region = aggregate."""
    lines = ['"Country Code","Region","IncomeGroup","SpecialNotes","TableName",']
    for code, region, name in countries:
        lines.append(f'"{code}","{region}","Low income","","{name}",')
    return "\n".join(lines)


def make_archive(indicator_csv, country_csv):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("API_X.Y_DS2_en_csv_v2_1.csv", indicator_csv)
        archive.writestr("Metadata_Country_API_X.Y_DS2_en_csv_v2_1.csv", country_csv)
        archive.writestr("Metadata_Indicator_API_X.Y_DS2_en_csv_v2_1.csv", "ignored")
    buffer.seek(0)
    return zipfile.ZipFile(buffer)


def test_parse_indicator_makes_a_tidy_table_for_the_chosen_years():
    text = make_indicator_csv([("Cameroon", "CMR", {1999: 40.0, 2000: 50.5, 2023: 60.0, 2024: 61.0})])
    table = fetch_data.parse_indicator(text, "SP.DYN.LE00.IN")
    assert list(table.columns) == ["country_code", "feature", "year", "value"]
    assert sorted(table["year"]) == list(range(2000, 2024))  # 1999 and 2024 are dropped
    assert (table["feature"] == "life_expectancy").all()
    assert table.loc[table["year"] == 2000, "value"].item() == 50.5


def test_parse_indicator_turns_blanks_into_nan():
    text = make_indicator_csv([("Cameroon", "CMR", {2000: 50.5})])
    table = fetch_data.parse_indicator(text, "SP.DYN.LE00.IN")
    assert table["value"].dtype == float
    assert table.loc[table["year"] == 2001, "value"].isna().all()


def test_parse_countries_drops_aggregates():
    text = make_country_csv([
        ("CMR", "Sub-Saharan Africa", "Cameroon"),
        ("WLD", "", "World"),
        ("IND", "South Asia", "India"),
    ])
    assert fetch_data.parse_countries(text) == {"CMR": "Cameroon", "IND": "India"}


def test_read_member_finds_files_by_prefix_and_names_missing_ones():
    archive = make_archive("a", "b")
    assert fetch_data.read_member(archive, "API_") == "a"
    with pytest.raises(ValueError, match="Nothing_"):
        fetch_data.read_member(archive, "Nothing_")


def test_build_dataset_pivots_and_drops_non_countries():
    rows = []
    for code in ("CMR", "WLD"):
        for number, feature in enumerate(fetch_data.FEATURES.values()):
            rows.append((code, feature, 2020, 10.0 + number))
    long_table = pd.DataFrame(rows, columns=["country_code", "feature", "year", "value"])
    wide = fetch_data.build_dataset(long_table, {"CMR": "Cameroon"})
    assert list(wide.columns) == ["country_code", "country", "year", *fetch_data.FEATURES.values()]
    assert wide["country_code"].tolist() == ["CMR"]
    assert wide.loc[0, "country"] == "Cameroon"
    assert wide.loc[0, "life_expectancy"] == 10.0
    assert wide.loc[0, "fertility_rate"] == 15.0


def test_build_dataset_names_the_missing_indicator():
    long_table = pd.DataFrame(
        [("CMR", "life_expectancy", 2020, 60.0)],
        columns=["country_code", "feature", "year", "value"],
    )
    with pytest.raises(ValueError, match="fertility_rate"):
        fetch_data.build_dataset(long_table, {"CMR": "Cameroon"})


def test_fetch_all_end_to_end_with_fake_downloads(monkeypatch):
    csv_text = make_indicator_csv([
        ("Cameroon", "CMR", {2020: 5.0}),
        ("World", "WLD", {2020: 9.0}),
    ])
    country_text = make_country_csv([("CMR", "Sub-Saharan Africa", "Cameroon"), ("WLD", "", "World")])
    monkeypatch.setattr(fetch_data, "download_archive", lambda code: make_archive(csv_text, country_text))
    data = fetch_data.fetch_all()
    assert len(data) == 24  # one country, years 2000-2023
    row = data[data["year"] == 2020].iloc[0]
    assert row["country"] == "Cameroon"
    assert row["gdp_per_capita"] == 5.0


class FakeResponse:
    def __init__(self, content=b"PK-fake-zip"):
        self.content = content

    def raise_for_status(self):
        pass


def test_get_bytes_retries_after_a_timeout(monkeypatch):
    calls = []

    def flaky_get(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise fetch_data.requests.Timeout("slow server")
        return FakeResponse()

    monkeypatch.setattr(fetch_data.requests, "get", flaky_get)
    monkeypatch.setattr(fetch_data.time, "sleep", lambda seconds: None)
    assert fetch_data.get_bytes("http://example.test", {}) == b"PK-fake-zip"
    assert len(calls) == 2


def test_get_bytes_gives_up_after_all_attempts(monkeypatch):
    def always_slow(*args, **kwargs):
        raise fetch_data.requests.Timeout("slow server")

    monkeypatch.setattr(fetch_data.requests, "get", always_slow)
    monkeypatch.setattr(fetch_data.time, "sleep", lambda seconds: None)
    with pytest.raises(fetch_data.requests.Timeout):
        fetch_data.get_bytes("http://example.test", {}, attempts=2)


def test_get_bytes_rejects_something_that_is_not_a_zip(monkeypatch):
    monkeypatch.setattr(fetch_data.requests, "get", lambda *a, **k: FakeResponse(b"<html>error</html>"))
    with pytest.raises(ValueError, match="Expected a zip"):
        fetch_data.get_bytes("http://example.test", {})