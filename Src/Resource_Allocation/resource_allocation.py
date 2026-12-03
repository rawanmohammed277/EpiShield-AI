
"""
EpiShield AI - Resource Allocation (Step 5)

Creates a transparent, configurable simulation for distributing limited resources
across Italian regions using next-day case forecasts and latest available
epidemiological indicators.

Run from the repository root:
    python "Src/Resource_Allocation/resource_allocation.py"

All resource quantities below are SIMULATION ASSUMPTIONS, not official stock data.
"""

from pathlib import Path
import math
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "Src" / "Processed Data"
FORECAST_PATH = BASE_DIR / "Src" / "Forecasting" / "outputs" / "next_day_forecast_by_region.csv"
RISK_PATH = BASE_DIR / "Src" / "Risk_Audit" / "outputs" / "regional_risk_scores.csv"
REGIONAL_DATA_PATH = PROCESSED_DIR / "model_regional_daily.csv"
POPULATION_PATH = PROCESSED_DIR / "population_clean.csv"
OUTPUT_DIR = BASE_DIR / "Src" / "Resource_Allocation" / "outputs"


# -------------------------
# Simulation resource pool
# Change these values when real inventory data becomes available.
# -------------------------
RESOURCE_POOL = {
    "general_beds": 500,
    "icu_beds": 50,
    "ventilators": 30,
    "medical_teams": 100,
    "medical_supply_kits": 10000,
}


# -------------------------
# Allocation assumptions
# -------------------------
RESOURCE_WEIGHTS = {
    "general_beds": {"priority": 1.00},
    "icu_beds": {"priority": 0.65, "icu_burden": 0.35},
    "ventilators": {"priority": 0.45, "icu_burden": 0.55},
    "medical_teams": {"priority": 0.80, "hospital_burden": 0.20},
    "medical_supply_kits": {
        "priority": 0.35,
        "forecast": 0.45,
        "active_cases": 0.20
    },
}


def minmax_score(series):
    """Scale a numeric series to [0, 1], safely handling constant columns."""
    values = pd.to_numeric(series, errors="coerce").fillna(0)

    low, high = values.min(), values.max()

    if pd.isna(low) or pd.isna(high) or high == low:
        return pd.Series(0.0, index=series.index)

    return (values - low) / (high - low)


def allocate_integer(total, weights):
    """Allocate an integer pool proportionally using the largest-remainder method."""
    weights = pd.to_numeric(weights, errors="coerce").fillna(0).clip(lower=0)

    if total <= 0 or weights.sum() <= 0:
        return pd.Series(0, index=weights.index, dtype="int64")

    exact = weights / weights.sum() * int(total)

    allocated = exact.apply(math.floor).astype(int)

    remainder = int(total) - int(allocated.sum())

    # Stable tie-breaking by original row order.
    fractions = (exact - allocated).sort_values(
        ascending=False,
        kind="stable"
    )

    if remainder:
        allocated.loc[fractions.index[:remainder]] += 1

    return allocated


def load_and_prepare_data():

    # Check required input files.
    for path in [FORECAST_PATH, RISK_PATH, REGIONAL_DATA_PATH, POPULATION_PATH]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required input file not found: {path}"
            )

    # Load datasets.
    forecast = pd.read_csv(FORECAST_PATH)
    risk = pd.read_csv(RISK_PATH)
    daily = pd.read_csv(REGIONAL_DATA_PATH)
    population = pd.read_csv(POPULATION_PATH)
    required_risk_columns = {
        "date",
        "denominazione_regione",
        "risk_score",
        "risk_level",
    }

    missing_risk_columns = required_risk_columns - set(risk.columns)

    if missing_risk_columns:
        raise ValueError(
            f"Risk file is missing columns: {sorted(missing_risk_columns)}"
        )

    risk["date"] = pd.to_datetime(risk["date"], errors="coerce")

    if risk["date"].isna().any():
        raise ValueError("Risk file contains invalid dates.")
    

    # -------------------------
    # Validate forecast columns
    # -------------------------
    required_forecast = {
        "codice_regione",
        "denominazione_regione",
        "Forecast_Target_Date",
        "Predicted_Next_Day_Cases"
    }

    missing = required_forecast - set(forecast.columns)

    if missing:
        raise ValueError(
            f"Forecast file is missing columns: {sorted(missing)}"
        )

    # -------------------------
    # Validate regional columns
    # -------------------------
    required_daily = {
        "date",
        "codice_regione",
        "denominazione_regione",
        "new_cases_per_100k",
        "nuovi_positivi",
        "ricoverati_con_sintomi",
        "terapia_intensiva",
        "totale_positivi"
    }

    missing = required_daily - set(daily.columns)

    if missing:
        raise ValueError(
            f"Regional dataset is missing columns: {sorted(missing)}"
        )

    # -------------------------
    # Prepare population data
    # -------------------------

    # Make sure population values are numeric.
    population["totale_generale"] = pd.to_numeric(
        population["totale_generale"],
        errors="coerce"
    ).fillna(0)

    # Aggregate age-band rows to one population value per region.
    population = population.groupby(
        ["codice_regione", "denominazione_regione"],
        as_index=False
    )["totale_generale"].sum().rename(
        columns={"totale_generale": "population_total"}
    )

    # -------------------------
    # Prepare daily regional data
    # -------------------------

    daily["date"] = pd.to_datetime(
        daily["date"],
        errors="coerce"
    )

    daily = daily.dropna(subset=["date"]).sort_values(
        ["codice_regione", "date"]
    ).copy()

    # Convert relevant columns to numeric values.
    daily["new_cases_per_100k"] = pd.to_numeric(
        daily["new_cases_per_100k"],
        errors="coerce"
    )

    daily["nuovi_positivi"] = pd.to_numeric(
        daily["nuovi_positivi"],
        errors="coerce"
    )

    # Merge population into daily data.
    daily = daily.merge(
        population,
        on=["codice_regione", "denominazione_regione"],
        how="left",
        validate="many_to_one"
    )

    daily["population_total"] = pd.to_numeric(
        daily["population_total"],
        errors="coerce"
    )

    # -------------------------
    # FIX: Calculate missing cases per 100k
    # -------------------------

    calculated_cases_per_100k = (
        daily["nuovi_positivi"]
        / daily["population_total"].replace(0, pd.NA)
        * 100000
    )

    # Keep original values when available.
    # Calculate new values only when the original values are missing.
    daily["new_cases_per_100k"] = (
        daily["new_cases_per_100k"].fillna(
            calculated_cases_per_100k
        )
    )

    # -------------------------
    # Latest available date
    # -------------------------

    latest_date = daily["date"].max()

    # Calculate 7-day average cases per 100k
    # using the last seven observations.
    daily["cases_7d_avg_per_100k"] = (
        daily.groupby("codice_regione")["new_cases_per_100k"]
        .transform(
            lambda s: s.rolling(7, min_periods=1).mean()
        )
    )

    # Previous 7-day average.
    daily["cases_7d_avg_previous"] = (
        daily.groupby("codice_regione")[
            "cases_7d_avg_per_100k"
        ].shift(7)
    )

    # Calculate 7-day growth rate.
    daily["growth_rate_7d"] = (
        (
            daily["cases_7d_avg_per_100k"]
            - daily["cases_7d_avg_previous"]
        )
        / daily["cases_7d_avg_previous"].replace(0, pd.NA)
    ).replace(
        [float("inf"), float("-inf")],
        pd.NA
    ).fillna(0)

    # Select the latest regional indicators.
    indicators = daily[
        daily["date"].eq(latest_date)
    ][[
        "codice_regione",
        "denominazione_regione",
        "date",
        "new_cases_per_100k",
        "cases_7d_avg_per_100k",
        "growth_rate_7d",
        "ricoverati_con_sintomi",
        "terapia_intensiva",
        "totale_positivi"
    ]].copy().rename(
        columns={"date": "latest_observed_date"}
    )
    # Merge latest risk assessment results.
    risk_latest_date = risk["date"].max()

    if risk_latest_date != latest_date:
        raise ValueError(
            f"Risk date ({risk_latest_date.date()}) does not match "
            f"latest regional data date ({latest_date.date()})."
        )

    if risk.duplicated(["denominazione_regione", "date"]).any():
        raise ValueError("Risk file contains duplicate region-date records.")

    risk_latest = risk[
        risk["date"] == latest_date
    ][["denominazione_regione", "risk_score", "risk_level"]]

    indicators = indicators.merge(
        risk_latest,
        on="denominazione_regione",
        how="left",
        validate="one_to_one"
    )

    if indicators["risk_score"].isna().any():
        missing_regions = indicators.loc[
            indicators["risk_score"].isna(),
            "denominazione_regione"
        ].tolist()
        raise ValueError(f"Missing risk scores for regions: {missing_regions}")
    # -------------------------
    # Merge forecast and indicators
    # -------------------------

    data = forecast.merge(
        indicators,
        on=["codice_regione", "denominazione_regione"],
        how="left",
        validate="one_to_one"
    )

    data = data.merge(
        population,
        on=["codice_regione", "denominazione_regione"],
        how="left",
        validate="many_to_one"
    )

    # Convert forecast values to numeric.
    data["Predicted_Next_Day_Cases"] = pd.to_numeric(
        data["Predicted_Next_Day_Cases"],
        errors="coerce"
    ).clip(lower=0)

    # Clean remaining numeric columns.
    for col in [
        "new_cases_per_100k",
        "cases_7d_avg_per_100k",
        "growth_rate_7d",
        "ricoverati_con_sintomi",
        "terapia_intensiva",
        "totale_positivi",
        "population_total"
    ]:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        ).fillna(0)

    if data["Predicted_Next_Day_Cases"].isna().any():
        raise ValueError(
            "Forecast contains missing or invalid predicted case values."
        )

    return data, latest_date


def calculate_priority(data):

    # Convert raw counts to population-adjusted rates where possible.
    population = data["population_total"].replace(0, pd.NA)

    data["hospitalized_per_100k"] = (
        data["ricoverati_con_sintomi"] / population * 100000
    ).fillna(0)

    data["icu_per_100k"] = (
        data["terapia_intensiva"] / population * 100000
    ).fillna(0)

    data["active_cases_per_100k"] = (
        data["totale_positivi"] / population * 100000
    ).fillna(0)

    # Percentile ranks make differently scaled indicators comparable.
    data["forecast_score"] = (
        data["Predicted_Next_Day_Cases"].rank(pct=True)
    )
    
    data["risk_score_component"] = (
        data["risk_score"].rank(pct=True)
    )

    data["incidence_score"] = (
        data["new_cases_per_100k"].rank(pct=True)
    )

    data["trend_score"] = minmax_score(
        data["growth_rate_7d"]
    )

    data["hospital_burden_score"] = (
        data["hospitalized_per_100k"].rank(pct=True)
    )

    data["icu_burden_score"] = (
        data["icu_per_100k"].rank(pct=True)
    )

    # Weighted priority score.
    data["priority_score"] = (
    0.30 * data["forecast_score"]
    + 0.25 * data["risk_score_component"]
    + 0.15 * data["incidence_score"]
    + 0.10 * data["trend_score"]
    + 0.10 * data["hospital_burden_score"]
    + 0.10 * data["icu_burden_score"]
    ) * 100 

    # Assign priority levels.
    data["priority_level"] = pd.cut(
        data["priority_score"],
        bins=[-0.001, 33.333, 66.666, 100.001],
        labels=["Low", "Moderate", "High"],
        include_lowest=True
    ).astype(str)

    data["resource_priority_weight"] = (
        data["priority_score"].clip(lower=0)
    )

    return data


def run_allocation(data):

    data = data.copy()

    data["forecast_weight"] = minmax_score(
        data["Predicted_Next_Day_Cases"]
    )

    data["active_cases_weight"] = minmax_score(
        data["totale_positivi"]
    )

    data["hospital_burden_weight"] = minmax_score(
        data["ricoverati_con_sintomi"]
    )

    data["icu_burden_weight"] = minmax_score(
        data["terapia_intensiva"]
    )

    component_map = {
        "priority": data["resource_priority_weight"],
        "forecast": data["forecast_weight"],
        "active_cases": data["active_cases_weight"],
        "hospital_burden": data["hospital_burden_weight"],
        "icu_burden": data["icu_burden_weight"],
    }

    # Allocate each resource according to its weights.
    for resource, weights in RESOURCE_WEIGHTS.items():

        allocation_weight = sum(
            component_map[component] * weight
            for component, weight in weights.items()
        )

        data[f"{resource}_allocated"] = allocate_integer(
            RESOURCE_POOL[resource],
            allocation_weight
        )

    return data


def main():

    print("\n========== EPISHIELD RESOURCE ALLOCATION ==========")

    data, latest_date = load_and_prepare_data()

    data = calculate_priority(data)

    data = run_allocation(data)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    target_date = str(
        data["Forecast_Target_Date"].iloc[0]
    )

    # -------------------------
    # Regional allocation output
    # -------------------------

    output_columns = [
        "codice_regione",
        "denominazione_regione",
        "latest_observed_date",
        "Forecast_Target_Date",
        "Predicted_Next_Day_Cases",
        "population_total",
        "new_cases_per_100k",
        "cases_7d_avg_per_100k",
        "growth_rate_7d",
        "ricoverati_con_sintomi",
        "terapia_intensiva",
        "totale_positivi",
        "hospitalized_per_100k",
        "icu_per_100k",
        "priority_score",
        "priority_level",
        "general_beds_allocated",
        "icu_beds_allocated",
        "ventilators_allocated",
        "medical_teams_allocated",
        "medical_supply_kits_allocated",
        "risk_score",
        "risk_level"
    ]

    results = data[output_columns].sort_values(
        ["priority_score", "Predicted_Next_Day_Cases"],
        ascending=False
    ).reset_index(drop=True)

    results.insert(
        0,
        "priority_rank",
        range(1, len(results) + 1)
    )

    results.to_csv(
        OUTPUT_DIR / "resource_allocation_by_region.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # -------------------------
    # Allocation summary
    # -------------------------

    summary_rows = []

    for resource, total in RESOURCE_POOL.items():

        col = f"{resource}_allocated"

        summary_rows.append({
            "resource": resource,
            "available_simulated_quantity": total,
            "allocated_quantity": int(results[col].sum()),
            "allocation_check": (
                "PASS"
                if int(results[col].sum()) == total
                else "CHECK"
            )
        })

    pd.DataFrame(summary_rows).to_csv(
        OUTPUT_DIR / "allocation_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # -------------------------
    # Regional priority ranking
    # -------------------------

    results[[
        "priority_rank",
        "denominazione_regione",
        "priority_score",
        "priority_level",
        "Predicted_Next_Day_Cases"
    ]].to_csv(
        OUTPUT_DIR / "regional_priority_ranking.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # -------------------------
    # Console results
    # -------------------------

    print(
        f"Latest observed epidemiological date: {latest_date.date()}"
    )

    print(f"Forecast target date: {target_date}")

    print(f"Regions processed: {len(results)}")

    print("\nTop 5 priority regions:")

    print(
        results[[
            "priority_rank",
            "denominazione_regione",
            "priority_score",
            "priority_level",
            "Predicted_Next_Day_Cases"
        ]].head().to_string(index=False)
    )

    print("\nAllocation totals:")

    print(
        pd.DataFrame(summary_rows).to_string(index=False)
    )

    print(f"\nOutput folder: {OUTPUT_DIR}")

    print("\nRESOURCE ALLOCATION COMPLETED.")


if __name__ == "__main__":
    main()
