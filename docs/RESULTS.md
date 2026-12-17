# Results

## Findings
- Test period: 357 complete delivery days, 2025-01-01 to 2025-12-31 (baseline information set).
- Most accurate forecast: ARX (24 hourly OLS), mean absolute error 22.3 EUR/MWh against 32.6 for last week's prices, 32% lower (Diebold-Mariano p < 0.001).
- Most valuable forecast: a 1 MW / 2 MWh battery scheduled on the ARX model earned EUR 58,946 gross, 88% of the EUR 67,019 available with perfect foresight. Last week's prices captured 80%.
- Market in 2025: each MWh of solar earned 52% of the average price and 576 hours had a negative price.
- 15-minute products: on 88 days with quarter-hour prices, scheduling by quarter-hour raised the perfect-foresight margin by 16% over hourly scheduling.
- All margins are gross simulations for a price-taking battery: no fees, degradation, imbalance costs or capital costs.

## Accuracy and value
| | MAE (EUR/MWh) | MAE vs naive | Gross margin (EUR) | Share of perfect | Loss days | Rank corr. |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal naive (last week) | 32.6 | 1.00 | 53,944 | 80% | 10 | 0.79 |
| ARX (24 hourly OLS) | 22.3 | 0.68 | 58,946 | 88% | 4 | 0.84 |
| LightGBM | 23.2 | 0.71 | 57,315 | 86% | 4 | 0.84 |
| Perfect foresight |  |  | 67,019 | 100% | 0 |  |

## Diebold-Mariano tests
| Comparison | Days | Mean loss difference (EUR/MWh) | DM statistic | p-value |
|---|---:|---:|---:|---:|
| LightGBM vs ARX (24 hourly OLS) | 357 | 0.90 | 2.19 | 0.029 |
| LightGBM vs Seasonal naive (last week) | 357 | -9.42 | -7.47 | < 0.001 |
| ARX (24 hourly OLS) vs Seasonal naive (last week) | 357 | -10.31 | -8.07 | < 0.001 |

Negative mean difference: the first model has smaller absolute errors.

## Figures
### What each forecast is worth to the battery

![What each forecast is worth to the battery](figures/value.png)

### One test day: prices, forecasts and the battery schedule

![One test day: prices, forecasts and the battery schedule](figures/example_day.png)

### Forecast error by delivery hour

![Forecast error by delivery hour](figures/errors_by_hour.png)

### Monthly prices and negative-price hours

![Monthly prices and negative-price hours](figures/market.png)

### Solar and wind capture rates

![Solar and wind capture rates](figures/capture.png)

## Run record
Raw tables are in [results/](results/). `run.txt` records the command-line options and a SHA-256 hash of the hourly input data.

Data: Bundesnetzagentur | SMARD.de, licensed CC BY 4.0. Processing: aggregation to hours, calendar alignment, modelling.
