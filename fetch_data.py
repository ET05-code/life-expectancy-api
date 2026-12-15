"""Extract: download World Bank data for every country and build one table.

The World Bank's JSON data service timed out for us, so we use its bulk file
download instead: one small zip file per indicator, with years as columns.
"""

import io
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

API = "https://api.worldbank.org/v2"

# World Bank indicator code -> short column name.
FEATURES = {
    "SP.DYN.LE00.IN": "life_expectancy",
    "NY.GDP.PCAP.CD": "gdp_per_capita",
    "IT.NET.USER.ZS": "internet_users",
    "SP.URB.TOTL.IN.ZS": "urban_population",
    "SH.XPD.CHEX.GD.ZS": "health_spending",
    "SP.DYN.TFRT.IN": "fertility_rate",
}

START_YEAR = 2000
END_YEAR = 2023
OUTPUT = Path("data/life_expectancy.csv")


def get_bytes(url, params, attempts=3):
    """Download a file. A timeout or dropped connection is retried."""
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(url, params=params, timeout=60)
            response.raise_for_status()
            break
        except (requests.Timeout, requests.ConnectionError):
            if attempt == attempts:
                raise
            time.sleep(3 * attempt)
    if not response.content.startswith(b"PK"):  # every zip file starts with PK
        raise ValueError(f"Expected a zip file from {url}, got: {response.content[:100]!r}")
    return response.content


def download_archive(code):
    """Download the zip file for one indicator."""
    content = get_bytes(f"{API}/en/indicator/{code}", {"downloadformat": "csv"})
    return zipfile.ZipFile(io.BytesIO(content))


def read_member(archive, prefix):
    """Read the text file inside the zip whose name starts with `prefix`."""
    for name in archive.namelist():
        if name.startswith(prefix):
            return archive.read(name).decode("utf-8-sig")
    raise ValueError(f"No file starting with {prefix!r} in the zip: {archive.namelist()}")


def parse_indicator(text, code):
    """Turn one indicator's file (years as columns) into a tidy long table."""
    lines = text.splitlines()
    # The file starts with a few description lines before the real header.
    start = next(i for i, line in enumerate(lines) if line.lstrip('"').startswith("Country Name"))
    table = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    years = [c for c in table.columns if c.isdigit() and START_YEAR <= int(c) <= END_YEAR]
    long_table = table.melt(
        id_vars="Country Code", value_vars=years, var_name="year", value_name="value"
    ).rename(columns={"Country Code": "country_code"})
    long_table["feature"] = FEATURES[code]
    long_table["year"] = long_table["year"].astype(int)
    long_table["value"] = pd.to_numeric(long_table["value"], errors="coerce")
    return long_table[["country_code", "feature", "year", "value"]]


def parse_countries(text):
    """Real countries only: regions like 'World' have an empty Region."""
    table = pd.read_csv(io.StringIO(text))
    real = table[table["Region"].notna()]
    return dict(zip(real["Country Code"], real["TableName"]))


def build_dataset(long_table, countries):
    """Keep real countries and make one row per country and year."""
    table = long_table[long_table["country_code"].isin(countries)]
    wide = table.pivot(
        index=["country_code", "year"], columns="feature", values="value"
    ).reset_index()
    wide.columns.name = None
    missing = [name for name in FEATURES.values() if name not in wide.columns]
    if missing:
        raise ValueError(f"No data came back for: {', '.join(missing)}")
    wide.insert(1, "country", wide["country_code"].map(countries))
    return wide[["country_code", "country", "year", *FEATURES.values()]]


def fetch_all():
    tables = []
    countries = None
    for code, name in FEATURES.items():
        print(f"  downloading {name}...", flush=True)
        archive = download_archive(code)
        tables.append(parse_indicator(read_member(archive, "API_"), code))
        if countries is None:
            countries = parse_countries(read_member(archive, "Metadata_Country"))
    return build_dataset(pd.concat(tables, ignore_index=True), countries)


if __name__ == "__main__":
    data = fetch_all()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT, index=False)
    print(f"Saved {len(data)} rows for {data['country_code'].nunique()} countries")
    print()
    print("Missing values per column:")
    print(data.isna().sum())