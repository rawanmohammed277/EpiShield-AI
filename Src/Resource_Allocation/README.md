# EpiShield AI — Step 5: Resource Allocation

## Purpose
This module distributes a **simulated limited pool** of medical resources across the 21 regions. It uses the existing next-day forecast and the latest regional epidemiological data available in the repository.

## Run
From the project root:

```powershell
python "Src/Resource_Allocation/resource_allocation.py"
```

Dependencies: `pandas`.

## Inputs
- `Src/Forecasting/outputs/next_day_forecast_by_region.csv`
  - Next-day predicted cases and forecast target date.
- `Src/Processed Data/model_regional_daily.csv`
  - Latest observed regional cases, hospitalizations, ICU occupancy and daily incidence.
- `Src/Processed Data/population_clean.csv`
  - Regional population, aggregated across age bands.

The module calculates risk/priority indicators again from the **same latest observed date** as the forecast input (currently 2025-01-08). This avoids merging the existing Risk Audit export dated 2025-01-01 with a forecast for 2025-01-09. It does not modify Step 4 files.

## Priority score
Each indicator is converted to a comparable regional percentile/range score. The weighted score is:

| Indicator | Weight |
|---|---:|
| Next-day forecast cases | 35% |
| Latest daily cases per 100k | 20% |
| 7-day trend | 15% |
| Hospitalized per 100k | 15% |
| ICU per 100k | 15% |

The resulting score is used to rank regions and label them Low, Moderate or High. These are relative priorities among the regions in this run, not clinical diagnoses.

## Simulated resource pool
These are configurable demonstration assumptions, **not verified Italian inventory figures**:

| Resource | Simulated total |
|---|---:|
| General beds | 500 |
| ICU beds | 50 |
| Ventilators | 30 |
| Medical teams | 100 |
| Medical supply kits | 10,000 |

Edit `RESOURCE_POOL` at the top of `resource_allocation.py` to test different stock levels. Each pool is distributed as whole units using the largest-remainder method, so the regional allocations add up exactly to the configured total.

Resource-specific weighting:
- General beds: overall regional priority.
- ICU beds: 65% overall priority, 35% current ICU burden.
- Ventilators: 45% overall priority, 55% current ICU burden.
- Medical teams: 80% overall priority, 20% current hospitalization burden.
- Supply kits: 35% overall priority, 45% forecast cases, 20% active cases.

## Outputs
Saved under `Src/Resource_Allocation/outputs/`:
- `resource_allocation_by_region.csv` — full regional allocation and indicators.
- `regional_priority_ranking.csv` — compact priority ranking for charts/maps.
- `allocation_summary.csv` — configured pool, allocated total and validation check.

## Important limitations
1. Quantities are simulations until the team provides real available stock and operational constraints.
2. The method is a transparent baseline allocation heuristic, not a clinically validated optimization model.
3. It currently distributes all configured stock; it does not yet include regional storage capacity, transport time, minimum reserve, lead time, or fairness constraints.
4. The forecast is for 2025-01-09 because that is the target date in the supplied project outputs. The script reads the available project data; it does not claim to forecast the current real-world epidemic.
