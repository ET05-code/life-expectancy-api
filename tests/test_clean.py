import numpy as np
import pandas as pd

import clean


def make_data():
    return pd.DataFrame(
        {
            "country_code": ["AAA", "AAA", "BBB", "CCC"],
            "country": ["A", "A", "B", "C"],
            "year": [2000, 2001, 2000, 2000],
            "life_expectancy": [60.0, 61.0, 70.0, 80.0],
            "gdp_per_capita": [1000.0, 1100.0, np.nan, 5000.0],
            "internet_users": [1.0, 2.0, 3.0, 4.0],
            "urban_population": [30.0, 31.0, 32.0, 33.0],
            "health_spending": [4.0, 4.5, 5.0, np.nan],
            "fertility_rate": [5.0, 4.9, 2.0, 1.5],
        }
    )


def test_feature_columns_exclude_the_target():
    assert clean.TARGET == "life_expectancy"
    assert clean.TARGET not in clean.FEATURE_COLUMNS
    assert len(clean.FEATURE_COLUMNS) == 5


def test_drop_incomplete_rows_keeps_only_complete_rows():
    cleaned = clean.drop_incomplete_rows(make_data())
    assert cleaned["country_code"].tolist() == ["AAA", "AAA"]
    assert cleaned.index.tolist() == [0, 1]  # numbering starts fresh
    assert not cleaned.isna().any().any()


def test_drop_incomplete_rows_drops_rows_with_no_target():
    data = make_data()
    data.loc[0, "life_expectancy"] = np.nan
    cleaned = clean.drop_incomplete_rows(data)
    assert cleaned["year"].tolist() == [2001]


def test_drop_incomplete_rows_does_not_change_the_input():
    data = make_data()
    clean.drop_incomplete_rows(data)
    assert len(data) == 4


def test_describe_dropped_counts_and_compares():
    raw = make_data()
    summary = clean.describe_dropped(raw, clean.drop_incomplete_rows(raw))
    assert summary["rows_before"] == 4
    assert summary["rows_after"] == 2
    assert summary["rows_dropped"] == 2
    assert summary["countries_before"] == 3
    assert summary["countries_after"] == 1
    assert summary["mean_kept"] == 60.5
    assert summary["mean_dropped"] == 75.0

    """Transform: clean the downloaded data so a model can learn from it."""

from pathlib import Path

import pandas as pd

from fetch_data import FEATURES

INPUT = Path("data/life_expectancy.csv")
OUTPUT = Path("data/clean.csv")

TARGET = "life_expectancy"  # what we want to predict
FEATURE_COLUMNS = [name for name in FEATURES.values() if name != TARGET]  # what we predict from


def drop_incomplete_rows(data):
    """Keep only rows where the target and every feature are known."""
    return data.dropna(subset=[TARGET, *FEATURE_COLUMNS]).reset_index(drop=True)


def describe_dropped(raw, cleaned):
    """Count what was removed and check whether the removed rows are different."""
    dropped = raw.loc[~raw.index.isin(raw.dropna(subset=[TARGET, *FEATURE_COLUMNS]).index)]
    return {
        "rows_before": len(raw),
        "rows_after": len(cleaned),
        "rows_dropped": len(dropped),
        "countries_before": raw["country_code"].nunique(),
        "countries_after": cleaned["country_code"].nunique(),
        "mean_kept": cleaned[TARGET].mean(),
        "mean_dropped": dropped[TARGET].mean(),
    }


def find_big_jumps(data, max_change=5.0):
    """Find rows where life expectancy moved more than `max_change` years in one year.

    Real life expectancy changes slowly, so a big jump is a shock or a data error.
    Rows are only compared with the year right before them in the same country.
    """
    ordered = data.sort_values(["country_code", "year"])
    by_country = ordered.groupby("country_code")
    ordered = ordered.assign(
        change=by_country[TARGET].diff(),
        years_apart=by_country["year"].diff(),
    )
    big = ordered[(ordered["years_apart"] == 1) & (ordered["change"].abs() > max_change)]
    order = big["change"].abs().sort_values(ascending=False).index
    return big.loc[order, ["country", "year", TARGET, "change"]]


if __name__ == "__main__":
    raw = pd.read_csv(INPUT)
    cleaned = drop_incomplete_rows(raw)
    summary = describe_dropped(raw, cleaned)
    print(f"Rows: {summary['rows_before']} -> {summary['rows_after']} (dropped {summary['rows_dropped']})")
    print(f"Countries: {summary['countries_before']} -> {summary['countries_after']}")
    print(f"Average life expectancy, kept rows: {summary['mean_kept']:.1f}")
    print(f"Average life expectancy, dropped rows: {summary['mean_dropped']:.1f}")
    print()
    jumps = find_big_jumps(raw)
    print(f"Years where life expectancy moved more than 5 years in one year: {len(jumps)}")
    print(f"Countries involved: {jumps['country'].nunique()}")
    print(jumps.head(25).round(1).to_string(index=False))
    cleaned.to_csv(OUTPUT, index=False)
    print()
    print(f"Saved {OUTPUT}")
    

def make_series(country_code, years, values):
    return pd.DataFrame(
        {
            "country_code": country_code,
            "country": country_code,
            "year": years,
            "life_expectancy": values,
        }
    )


def test_find_big_jumps_flags_a_sudden_drop_and_the_recovery():
    data = make_series("AAA", [2000, 2001, 2002, 2003], [60.0, 61.0, 20.0, 62.0])
    jumps = clean.find_big_jumps(data)
    assert jumps["year"].tolist() == [2003, 2002]  # biggest change first
    assert jumps["change"].round(1).tolist() == [42.0, -41.0]


def test_find_big_jumps_ignores_small_changes_and_other_countries():
    data = pd.concat(
        [
            make_series("AAA", [2000, 2001], [50.0, 51.0]),
            make_series("BBB", [2000, 2001], [80.0, 81.0]),  # 29 years above AAA, not a jump
        ]
    )
    assert clean.find_big_jumps(data).empty


def test_find_big_jumps_ignores_gaps_in_the_years():
    data = make_series("AAA", [2000, 2005], [50.0, 70.0])
    assert clean.find_big_jumps(data).empty


def test_every_excluded_country_has_a_reason():
    assert "CAF" in clean.EXCLUDED_COUNTRIES
    assert all(len(reason) > 20 for reason in clean.EXCLUDED_COUNTRIES.values())


def test_drop_excluded_countries_removes_only_the_listed_ones():
    data = pd.concat([make_series("CAF", [2000], [14.7]), make_series("CMR", [2000], [50.0])])
    result = clean.drop_excluded_countries(data)
    assert result["country_code"].tolist() == ["CMR"]
    assert result.index.tolist() == [0]


def test_clean_data_applies_both_steps_and_describe_dropped_counts_them():
    raw = make_data()
    caf = make_data().iloc[[0]].assign(country_code="CAF", country="Central African Republic")
    raw = pd.concat([raw, caf], ignore_index=True)
    cleaned = clean.clean_data(raw)
    assert cleaned["country_code"].tolist() == ["AAA", "AAA"]
    summary = clean.describe_dropped(raw, cleaned)
    assert summary["rows_dropped"] == 3  # one excluded country row + two incomplete rows