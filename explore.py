"""Look at the data before cleaning it."""

import pandas as pd

data = pd.read_csv("data/life_expectancy.csv")
features = [c for c in data.columns if c not in ("country_code", "country", "year")]

print("Shape:", data.shape)
print()
print(data.head(3).to_string())
print()
print("Summary of each column:")
print(data[features].describe().round(1).to_string())
print()
print("Missing values by year:")
print(data[features].isna().groupby(data["year"]).sum().to_string())
print()
print("Countries with the most missing values:")
by_country = data[features].isna().groupby(data["country"]).sum().sum(axis=1)
print(by_country.sort_values(ascending=False).head(10).to_string())
print()
latest = data[data["year"] == data["year"].max()]
print("Lowest life expectancy in the latest year:")
print(latest.nsmallest(3, "life_expectancy")[["country", "life_expectancy"]].to_string(index=False))
print("Highest life expectancy in the latest year:")
print(latest.nlargest(3, "life_expectancy")[["country", "life_expectancy"]].to_string(index=False))