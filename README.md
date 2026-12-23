# MA515 (FDS) Project: Can crop fires and weather explain and forecast Delhi's PM2.5?


## What this project does
Using 2,009 daily observations for Delhi (1 Jan 2015 - 1 Jul 2020), it asks:
1. **RQ1** - At what lag do Punjab/Haryana fire counts correlate with Delhi PM2.5 in the burning season, and does it survive weather adjustment?
2. **RQ2** - Do weather and fire features improve next-day PM2.5 forecasts over persistence and an autoregressive model?
3. **RQ3** - Can next-day "very poor" days (PM2.5 >= 120 ug/m3) be classified?

Feature sets: **A** = past PM2.5 + calendar, **B** = A + weather, **C** = B + fire features.

Models: MLR, Ridge, Lasso, PCR, Random Forest, ANN (regression); logistic regression, QDA, SVM, Random Forest, ANN (classification); PCA, K-means, hierarchical clustering (unsupervised). Chronological split (train 2015-2017, test 2018 - Jun 2020), 4-fold time-series CV for tuning, paired moving-block bootstrap for uncertainty.

## Data (all free)
| Source | What | How |
|---|---|---|
| CPCB daily air quality (Kaggle `rohanrao/air-quality-data-in-india`) | `city_day.csv`, Delhi rows only | Download from https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india into `data/` |
| NASA FIRMS VIIRS S-NPP (`VIIRS_SNPP_SP`) | Fire detections in box W 73.8, S 28.4, E 77.6, N 32.6 | Free MAP_KEY from https://firms.modaps.eosdis.nasa.gov/api/map_key/ and set `FIRMS_MAP_KEY`; or save an Archive Download CSV as `data/fires_raw.csv` |
| Open-Meteo Historical Weather (ERA5) | Hourly weather at Delhi (28.61 N, 77.21 E) | Downloaded automatically, no key; cached to `data/weather_delhi_hourly.csv` |

## Run locally
```bash
pip install pandas numpy scikit-learn matplotlib seaborn requests scipy
export FIRMS_MAP_KEY=your_key        # Windows: set FIRMS_MAP_KEY=your_key
python pipeline.py
```
Optional environment variables: `DATA_DIR` (default `data`), `OUT_DIR` (default `outputs`).
Run time is roughly 10-30 minutes because of the tuning grids.

## Run on Kaggle
1. New Notebook, turn **Internet on**, **Add Input** -> the CPCB dataset above.
2. Add-ons -> Secrets: add `FIRMS_MAP_KEY`.
3. Put the contents of `pipeline.py` in a cell that starts with `%%writefile pipeline.py` (that line must be the very first line of the cell).
4. Setup cell:
```python
import os, shutil, glob
from kaggle_secrets import UserSecretsClient
src = glob.glob("/kaggle/input/**/city_day.csv", recursive=True)[0]
os.makedirs("/kaggle/working/data", exist_ok=True)
shutil.copy(src, "/kaggle/working/data/city_day.csv")
os.environ["DATA_DIR"] = "/kaggle/working/data"
os.environ["OUT_DIR"] = "/kaggle/working/outputs"
os.environ["FIRMS_MAP_KEY"] = UserSecretsClient().get_secret("FIRMS_MAP_KEY")
```
5. `!python pipeline.py`, then Save Version -> Save & Run All.

## Code structure (`pipeline.py`)
| Section | Contents |
|---|---|
| 0 Config | paths, seed (42), date range, fire box, split date, severe threshold, Diwali dates |
| 1 Data acquisition | CPCB load, Open-Meteo download, FIRMS download/aggregation |
| 2 Features | lags, rolling means, calendar, Diwali flag, fire features, wind-weighted `eff_fire`, targets |
| 3 EDA | summary stats, missing values, outliers, seasonality, correlations, RQ1 lag correlations (raw and weather-adjusted) |
| 3b Unsupervised | PCA, K-means (silhouette/elbow), Ward hierarchical clustering |
| 4 Modelling | regression and classification experiments, tuning, bootstrap, importance, diagnostics |
| 5 Main | runs everything |

## Outputs
CSV tables in `outputs/`: `modelling_dataset`, `summary_stats`, `pca_loadings`, `kmeans_profiles`, `regression_results`, `feature_effect_bootstrap`, `vs_persistence_bootstrap`, `bootstrap_rmse`, `train_vs_test_rmse`, `lasso_coefficients`, `permutation_importance`, `classification_results`, `classification_bootstrap`.
Figures in `outputs/figures/`: `eda_*`, `rq1_*`, `unsup_*`, `reg_*`, `cls_*`.

## Known limitations
See Section 7 of the report: VIIRS detection gaps, rectangular fire box, two failed FIRMS windows (24 and 29 Aug 2015, zero-filled), COVID-19 months in the test period, distribution shift between train and test, observed (not forecast) weather, single city.
