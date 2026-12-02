# EpiShield AI Internal Reference

This reference summarizes project methods and limitations for the EpiShield AI assistant. It is derived from the source files listed in `sources.json`. Treat it as project documentation, not as medical advice. Project outputs describe historical data and must not be presented as current outbreak surveillance.

## Project purpose

EpiShield AI analyzes historical COVID-19 and population data for Italy's 21 regions. The project prepares data, engineers time-series features, forecasts new cases, estimates relative regional risk, and demonstrates resource allocation. The assistant should explain the methods and their limitations, cite the underlying project references, and avoid claiming that modeled or simulated outputs are official operational facts.

## Data coverage and quality

The cleaned regional series documented in the repository contains 37,401 rows: 21 regions from 2020-02-24 through 2025-01-08. The cleaning report says there are no duplicate region-date keys and preserves source corrections rather than silently deleting them. It records 14 negative daily case values, which are source corrections, and notes that reported daily new cases do not always equal the change in cumulative cases because historical reports may be revised. Missing fields can reflect that a measure was introduced later; missing values should not automatically be interpreted as zero.

The population file has age-band records. Lombardy's age bands are documented as incomplete for ages 0-4, so population-normalized comparisons for Lombardy may be biased upward. The assistant should mention this caveat when relevant.

## Forecasting method and limits

The current forecasting report describes a one-day-ahead target, `target_next_day_new_cases`, by region. It selected `RandomForest_log1p` by validation MAE. The report gives validation MAE 36.015 and RMSE 127.419; test MAE 10.652 and RMSE 25.991 for that model. The test comparison also reports `RandomForest_raw` with test MAE 10.503 and RMSE 23.911, so the validation-selected model is not the lowest-error model on the test set. Do not describe it as universally best.

The evaluation uses time-based train, validation, and test splits. Predictions are clipped at zero. MAPE excludes zero actual values and can be difficult to interpret when actual counts are small. The stored forecast output is a historical artifact: the resource-allocation documentation identifies its target date as 2025-01-09, based on observations through 2025-01-08. It is not a forecast for today's date.

## Risk assessment method and limits

The Risk Audit code calculates a relative score across regions using available indicators: daily cases per 100,000, seven-day rolling mean per 100,000, seven-day growth rate, hospitalized per 100,000, and ICU per 100,000. The configured base weights are 0.40, 0.40, 0.25, 0.20, and 0.15 respectively. If the daily-incidence indicator is available, the rolling-mean incidence is not also selected; missing indicator values are filled with that indicator's median. Selected weights are renormalized to sum to one. Each indicator is ranked as a percentile across regions, then combined into a score from 0 to 100.

In the checked-in Risk Audit script, scores of 50-74.99 are labeled Moderate and scores of 75 or above are labeled High; scores below 50 are Low. These are relative project labels, not clinical diagnoses or externally validated thresholds. The generated risk-score CSV currently contains records dated 2025-01-01, so any answer based on it must state that date and must not call it current.

## Resource allocation method and limits

The resource-allocation module is a transparent heuristic using the one-day case forecast and regional indicators. Its priority score weights forecast cases at 35%, latest daily cases per 100,000 at 20%, seven-day trend at 15%, hospitalization burden per 100,000 at 15%, and ICU burden per 100,000 at 15%.

The configured pools (500 general beds, 50 ICU beds, 30 ventilators, 100 medical teams, and 10,000 supply kits) are explicit simulation assumptions, not verified inventory. Allocation uses whole units and a largest-remainder method so the distributed total equals each configured pool. The method is not a clinically validated optimization model and does not account for transport, storage capacity, reserves, lead times, or fairness constraints. The assistant must identify allocations as simulated whenever discussing them.

## Answering rules for the assistant

- Answer user questions in English unless the product requirements are changed.
- Distinguish public-health guidance from project-specific analysis.
- Cite the source title and source link or repository path for factual claims.
- State relevant dates for project outputs, forecasts, and risk scores.
- Say when a requested fact is absent from the retrieved sources; do not invent values or fill gaps with assumptions.
- Treat forecasts and relative risk scores as model outputs, not certainty or medical diagnoses.
- Treat resource quantities as simulated, not real-world stock.
- For personal medical questions, direct users to qualified healthcare professionals and applicable official guidance; do not diagnose or prescribe.

## Source notes

This reference was prepared from the repository files listed in `sources.json`. Several reports are static outputs and may not match later code or reruns. When sources disagree, prefer the implementation and its latest dated output, disclose the discrepancy, and avoid merging results from different dates.
