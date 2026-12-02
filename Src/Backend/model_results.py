"""Read the latest generated model result files for the public API."""

from __future__ import annotations

import csv
from datetime import date
import math
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parents[2]
RESULT_FILES = {
    "forecast": PROJECT_DIR / "Src" / "Forecasting" / "outputs" / "next_day_forecast_by_region.csv",
    "risk": PROJECT_DIR / "Src" / "Risk_Audit" / "outputs" / "regional_risk_scores.csv",
    "risk_contributions": PROJECT_DIR / "Src" / "Risk_Audit" / "outputs" / "risk_indicator_contributions.csv",
    "regional_status": PROJECT_DIR / "Src" / "Risk_Audit" / "outputs" / "latest_regional_status.csv",
    "allocation": PROJECT_DIR / "Src" / "Resource_Allocation" / "outputs" / "resource_allocation_by_region.csv",
    "allocation_summary": PROJECT_DIR / "Src" / "Resource_Allocation" / "outputs" / "allocation_summary.csv",
    "trends": PROJECT_DIR / "Src" / "Processed Data" / "model_regional_daily.csv",
    "regions": PROJECT_DIR / "Src" / "Processed Data" / "region_dim.csv",
}


class ModelResultsError(RuntimeError):
    """An expected issue reading generated model results."""


_TEXT_FIELDS = {
    "codice_regione",
    "denominazione_regione",
    "date",
    "Forecast_Target_Date",
    "latest_observed_date",
    "Selected_Model",
    "risk_level",
    "priority_level",
    "target_date",
    "sigla_regione",
    "codice_nuts_1",
    "codice_nuts_2",
}


def _parse_value(field: str, value: str | None) -> str | int | float | None:
    if value is None or value == "":
        return None
    if field in _TEXT_FIELDS:
        return value
    try:
        number = float(value)
    except ValueError:
        return value
    if not math.isfinite(number):
        return None
    if number.is_integer():
        return int(number)
    return number


def _read_csv(result_name: str) -> list[dict[str, Any]]:
    path = RESULT_FILES[result_name]
    if not path.is_file():
        raise ModelResultsError(
            f"The {result_name} result is unavailable. Generate the model output first."
        )
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            return [
                {field: _parse_value(field, value) for field, value in row.items()}
                for row in csv.DictReader(source)
            ]
    except (OSError, csv.Error) as error:
        raise ModelResultsError(f"Could not read {result_name} results: {error}") from error


def _date_as_of(rows: list[dict[str, Any]], *date_fields: str) -> str | None:
    candidates = [row.get(field, "").strip() for row in rows for field in date_fields]
    valid_dates = []
    for value in candidates:
        try:
            valid_dates.append(date.fromisoformat(value))
        except ValueError:
            continue
    return max(valid_dates).isoformat() if valid_dates else None


def _filter_region(rows: list[dict[str, Any]], region: str | None) -> list[dict[str, Any]]:
    if not region:
        return rows
    normalized_region = region.strip().casefold()
    return [
        row for row in rows
        if row.get("denominazione_regione", "").strip().casefold() == normalized_region
    ]


def _response(result_name: str, rows: list[dict[str, Any]], region: str | None = None) -> dict[str, Any]:
    selected = _filter_region(rows, region)
    if region and not selected:
        raise KeyError(region)
    date_fields = ("Forecast_Target_Date", "date", "latest_observed_date")
    return {
        "status": "success",
        "result": result_name,
        "data_as_of": _date_as_of(selected, *date_fields),
        "count": len(selected),
        "data": selected,
    }


def get_forecast(region: str | None = None) -> dict[str, Any]:
    return _response("forecast", _read_csv("forecast"), region)


def get_risk(region: str | None = None) -> dict[str, Any]:
    scores = _filter_region(_read_csv("risk"), region)
    if region and not scores:
        raise KeyError(region)

    contributions = _read_csv("risk_contributions")
    regional_status = _read_csv("regional_status")
    contribution_by_region = {
        row.get("denominazione_regione", "").strip().casefold(): row
        for row in _filter_region(contributions, region)
    }
    status_by_region = {
        row.get("denominazione_regione", "").strip().casefold(): row
        for row in _filter_region(regional_status, region)
    }
    combined = []
    for score in scores:
        key = score.get("denominazione_regione", "").strip().casefold()
        combined.append({
            **score,
            "indicator_contributions": contribution_by_region.get(key),
            "latest_regional_status": status_by_region.get(key),
        })
    return _response("risk", combined, None)


def get_allocation(region: str | None = None) -> dict[str, Any]:
    return _response("allocation", _read_csv("allocation"), region)


def get_allocation_summary(region: str | None = None) -> dict[str, Any]:
    rows = _read_csv("allocation_summary")
    return {"status": "success", "count": len(rows), "data": rows}


def get_trends(region: str | None = None) -> dict[str, Any]:
    rows = _filter_region(_read_csv("trends"), region)
    if region and not rows:
        raise KeyError(region)
    all_dates = sorted({row.get("date") for row in rows if row.get("date")})
    keep_dates = set(all_dates[-60:])
    latest = [row for row in rows if row.get("date") in keep_dates]
    latest.sort(key=lambda row: (row.get("date") or "", row.get("denominazione_regione") or ""))
    return {"status": "success", "data_as_of": _date_as_of(latest, "date"), "count": len(latest), "data": latest}


def get_regions(region: str | None = None) -> dict[str, Any]:
    rows = _read_csv("regions")
    fields = ("codice_regione", "denominazione_regione", "sigla_regione", "latitudine_regione", "longitudine_regione")
    return {"status": "success", "count": len(rows), "data": [{key: row.get(key) for key in fields} for row in rows]}
