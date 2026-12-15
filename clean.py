"""Transform: clean the downloaded data so a model can learn from it."""

from pathlib import Path

import pandas as pd

from fetch_data import FEATURES

INPUT = Path("data/life_expectancy.csv")
OUTPUT = Path("data/clean.csv")

TARGET = "life_expectancy"  # what we want to predict
FEATURE_COLUMNS = [name for name in FEATURES.values() if name != TARGET]  # what we predict from


# Countries left out on purpose, with the reason. Decided after looking at the data.
EXCLUDED_COUNTRIES = {
    "CAF": "Central African Republic: life expectancy swings by 20-40 years between "
    "neighbouring years (14.7 in 2009, 46.9 in 2010), which we could not trust.",
}


def drop_excluded_countries(data):
    """Remove the countries listed in EXCLUDED_COUNTRIES."""
    return data[~data["country_code"].isin(EXCLUDED_COUNTRIES)].reset_index(drop=True)


def drop_incomplete_rows(data):
    """Keep only rows where the target and every feature are known."""
    return data.dropna(subset=[TARGET, *FEATURE_COLUMNS]).reset_index(drop=True)


def clean_data(data):
    """Run every cleaning step, in order."""
    return drop_incomplete_rows(drop_excluded_countries(data))


def describe_dropped(raw, cleaned):
    """Count what was removed and check whether the removed rows are different."""
    kept_keys = pd.MultiIndex.from_frame(cleaned[["country_code", "year"]])
    dropped = raw[~pd.MultiIndex.from_frame(raw[["country_code", "year"]]).isin(kept_keys)]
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
    cleaned = clean_data(raw)
    summary = describe_dropped(raw, cleaned)
    print(f"Rows: {summary['rows_before']} -> {summary['rows_after']} (dropped {summary['rows_dropped']})")
    print(f"Countries: {summary['countries_before']} -> {summary['countries_after']}")
    print(f"Average life expectancy, kept rows: {summary['mean_kept']:.1f}")
    print(f"Average life expectancy, dropped rows: {summary['mean_dropped']:.1f}")
    print(f"Left out on purpose: {', '.join(EXCLUDED_COUNTRIES)}")
    print()
    jumps = find_big_jumps(cleaned)
    print(f"Big jumps still in the clean data: {len(jumps)} in {jumps['country'].nunique()} countries")
    print(jumps.head(10).round(1).to_string(index=False))
    cleaned.to_csv(OUTPUT, index=False)
    print()
    print(f"Saved {OUTPUT}")