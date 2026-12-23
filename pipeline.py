#!/usr/bin/env python3
"""
MA515 (FDS) Project
Models: MLR, Ridge, Lasso, PCR, Random Forest, ANN (regression); LogReg, QDA, SVM, RF, ANN (classification);
        PCA, K-means, hierarchical clustering (unsupervised); block bootstrap for CIs.
Title : Can upwind crop-fire activity and weather explain and forecast Delhi's PM2.5?

Data  : 1) CPCB daily air quality (Kaggle: rohanrao/air-quality-data-in-india -> city_day.csv)
        2) NASA FIRMS VIIRS active-fire detections over Punjab/Haryana (free MAP_KEY)
        3) Open-Meteo historical weather API (ERA5 reanalysis; free, no key)

Usage : 1. put city_day.csv in ./data/
        2. export FIRMS_MAP_KEY=xxxx      (or place data/fires_raw.csv from FIRMS archive download)
        3. python pipeline.py
Outputs: ./outputs/figures/*.png and ./outputs/*.csv
"""
import io
import os
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (RocCurveDisplay, average_precision_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score, silhouette_score)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

# --------------------------------------------------------------------------- #
# 0. CONFIG
# --------------------------------------------------------------------------- #
SEED = 42
DATA_DIR = os.environ.get("DATA_DIR", "data")
OUT_DIR = os.environ.get("OUT_DIR", "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

START, END = "2015-01-01", "2020-07-01"        # span of the CPCB Kaggle dataset
DELHI = (28.61, 77.21)                         # lat, lon
FIRE_BOX = (73.8, 28.4, 77.6, 32.6)            # west,south,east,north ~ Punjab + Haryana
SPLIT_DATE = "2018-01-01"                      # train < split <= test (time-ordered)
SEVERE_THRESHOLD = 120                         # CPCB PM2.5 'very poor' starts at >120 ug/m3 (verify)
DIWALI = ["2015-11-11", "2016-10-30", "2017-10-19", "2018-11-07", "2019-10-27", "2020-11-14"]


def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150)
    plt.close()


# --------------------------------------------------------------------------- #
# 1. DATA ACQUISITION
# --------------------------------------------------------------------------- #
def load_air():
    path = os.path.join(DATA_DIR, "city_day.csv")
    if not os.path.exists(path):
        sys.exit(f"Missing {path}. Download city_day.csv from Kaggle (rohanrao/air-quality-data-in-india).")
    a = pd.read_csv(path, parse_dates=["Date"])
    return a[a["City"] == "Delhi"].set_index("Date").sort_index()


def fetch_weather_hourly():
    path = os.path.join(DATA_DIR, "weather_delhi_hourly.csv")
    if os.path.exists(path):
        return pd.read_csv(path, parse_dates=["time"])
    r = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params=dict(latitude=DELHI[0], longitude=DELHI[1], start_date=START, end_date=END,
                    hourly="temperature_2m,relative_humidity_2m,precipitation,"
                           "surface_pressure,wind_speed_10m,wind_direction_10m",
                    timezone="Asia/Kolkata"),
        timeout=180)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df.to_csv(path, index=False)
    return df


def daily_weather(h):
    h = h.copy()
    # component of wind blowing FROM the north-west (315 deg) -> carries Punjab/Haryana smoke to Delhi
    h["nw_wind"] = h["wind_speed_10m"] * np.cos(np.deg2rad(h["wind_direction_10m"] - 315))
    h["date"] = h["time"].dt.floor("D")
    d = h.groupby("date").agg(temp=("temperature_2m", "mean"),
                              temp_range=("temperature_2m", lambda s: s.max() - s.min()),
                              rh=("relative_humidity_2m", "mean"),
                              rain=("precipitation", "sum"),
                              pressure=("surface_pressure", "mean"),
                              wind=("wind_speed_10m", "mean"),
                              nw_wind=("nw_wind", "mean"))
    return d


def fetch_fires_daily():
    daily_path = os.path.join(DATA_DIR, "fires_daily.csv")
    raw_path = os.path.join(DATA_DIR, "fires_raw.csv")
    if os.path.exists(daily_path):
        return pd.read_csv(daily_path, parse_dates=["date"], index_col="date")

    if os.path.exists(raw_path):                       # manual archive download from FIRMS
        raw = pd.read_csv(raw_path)
    else:                                              # API download (needs free MAP_KEY)
        key = os.environ.get("FIRMS_MAP_KEY")
        if not key:
            sys.exit("Set FIRMS_MAP_KEY (free: firms.modaps.eosdis.nasa.gov/api/map_key) "
                     "or place an archive download at data/fires_raw.csv")
        w, s, e, n = FIRE_BOX
        frames = []
        for start in pd.date_range(START, END, freq="5D"):
            url = (f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/VIIRS_SNPP_SP/"
                   f"{w},{s},{e},{n}/5/{start:%Y-%m-%d}")
            for _ in range(3):
                try:
                    r = requests.get(url, timeout=60)
                    if r.text.startswith("latitude"):
                        frames.append(pd.read_csv(io.StringIO(r.text)))
                        break
                    time.sleep(2)
                except requests.RequestException:
                    time.sleep(5)
            else:
                print("WARNING: failed window", start.date(), "-> check source/date availability")
        if not frames:
            sys.exit("No fire data retrieved. Use the FIRMS archive-download page instead.")
        raw = pd.concat(frames, ignore_index=True)
        raw.to_csv(raw_path, index=False)

    raw = raw[raw["confidence"].astype(str).str.lower().isin(["n", "h", "nominal", "high"])]
    raw["date"] = pd.to_datetime(raw["acq_date"])
    daily = raw.drop_duplicates().groupby("date").agg(fire_n=("frp", "size"), fire_frp=("frp", "sum"))
    daily = daily.reindex(pd.date_range(START, END, freq="D"), fill_value=0)
    daily.index.name = "date"
    daily.to_csv(daily_path)
    return daily


# --------------------------------------------------------------------------- #
# 2. DATASET + FEATURE ENGINEERING  (target = next-day PM2.5)
# --------------------------------------------------------------------------- #
def build_dataset(air, wx, fires):
    idx = pd.date_range(START, END, freq="D")
    df = pd.DataFrame(index=idx)
    df["pm25_t"] = air["PM2.5"].reindex(idx).interpolate(limit=3, limit_area="inside")
    df = df.join(wx).join(fires)
    df[["fire_n", "fire_frp"]] = df[["fire_n", "fire_frp"]].fillna(0)

    # autoregressive + calendar features
    for k in (1, 2, 6):
        df[f"pm25_l{k}"] = df["pm25_t"].shift(k)
    df["pm25_roll7"] = df["pm25_t"].rolling(7, min_periods=5).mean()
    m = df.index.month
    df["month_sin"], df["month_cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
    df["dow"] = df.index.dayofweek
    dw = pd.to_datetime(DIWALI)
    df["diwali"] = df.index.isin(dw.union(dw + pd.Timedelta(days=1))).astype(int)

    # fire features (smoke needs ~1-3 days to travel; wind must blow from NW to bring it)
    df["fire_l1"] = df["fire_n"].shift(1)
    df["fire_roll3"] = df["fire_n"].rolling(3, min_periods=1).mean()
    df["fire_roll7"] = df["fire_n"].rolling(7, min_periods=1).mean()
    df["fire_frp_roll3"] = df["fire_frp"].rolling(3, min_periods=1).mean()
    df["eff_fire"] = df["fire_roll3"] * df["nw_wind"].clip(lower=0)   # wind-weighted fire exposure
    for c in ["fire_n", "fire_l1", "fire_roll3", "fire_roll7", "fire_frp_roll3", "eff_fire"]:
        df[c + "_log"] = np.log1p(df[c])

    df["target"] = df["pm25_t"].shift(-1)
    df["severe_next"] = (df["target"] >= SEVERE_THRESHOLD).astype(float).where(df["target"].notna())
    return df


BASE = ["pm25_t", "pm25_l1", "pm25_l2", "pm25_l6", "pm25_roll7", "month_sin", "month_cos", "dow", "diwali"]
WX = ["temp", "temp_range", "rh", "rain", "pressure", "wind", "nw_wind"]
FIRE = ["fire_n_log", "fire_l1_log", "fire_roll3_log", "fire_roll7_log", "fire_frp_roll3_log", "eff_fire_log"]
FEATURE_SETS = {"A_base(AR+calendar)": BASE,
                "B_base+weather": BASE + WX,
                "C_base+weather+fire": BASE + WX + FIRE}


# --------------------------------------------------------------------------- #
# 3. EDA
# --------------------------------------------------------------------------- #
def run_eda(df, air):
    print("\n=== EDA ===")
    print("Rows:", len(df), "| period:", df.index.min().date(), "->", df.index.max().date())
    print("\nMissing values (% of days):")
    miss = air.isna().mean().mul(100).round(1).sort_values(ascending=False)
    print(miss.head(12))
    miss.plot.barh(figsize=(6, 6), title="Missing % per column (Delhi, raw CPCB)")
    savefig("eda_missing.png")

    print("\nSummary statistics:")
    print(df[["pm25_t"] + WX + ["fire_n", "fire_frp"]].describe().T.round(2))
    df[["pm25_t"] + WX + ["fire_n", "fire_frp"]].describe().T.round(2).to_csv(os.path.join(OUT_DIR, "summary_stats.csv"))

    # outliers (IQR rule) on PM2.5
    q1, q3 = df["pm25_t"].quantile([.25, .75])
    hi = q3 + 1.5 * (q3 - q1)
    print(f"\nPM2.5 IQR upper fence = {hi:.1f}; days above = {(df['pm25_t'] > hi).sum()} "
          "(genuine winter smog episodes -> kept, not removed)")

    # time series
    fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    df["pm25_t"].plot(ax=ax[0], lw=.7, title="Delhi daily PM2.5 (ug/m3)")
    ax[0].axhline(SEVERE_THRESHOLD, color="r", ls="--", lw=.8)
    df["fire_n"].plot(ax=ax[1], lw=.7, color="darkorange", title="Daily VIIRS fire detections (Punjab+Haryana box)")
    savefig("eda_timeseries.png")

    # seasonality (dual axis)
    mm = df.groupby(df.index.month)[["pm25_t", "fire_n"]].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(mm.index, mm["pm25_t"], color="steelblue", alpha=.7)
    ax.set_ylabel("mean PM2.5")
    ax2 = ax.twinx()
    ax2.plot(mm.index, mm["fire_n"], color="darkorange", marker="o")
    ax2.set_ylabel("mean daily fire count")
    ax.set_title("Seasonality: PM2.5 (bars) vs fire detections (line)")
    savefig("eda_seasonality.png")

    # distribution
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(df["pm25_t"].dropna(), bins=50, ax=ax[0]).set_title("PM2.5 (skewed -> log transform)")
    sns.histplot(np.log1p(df["pm25_t"].dropna()), bins=50, ax=ax[1]).set_title("log(1+PM2.5)")
    savefig("eda_distribution.png")

    # correlation heatmap
    cols = ["target", "pm25_t", "fire_n_log", "fire_roll3_log", "eff_fire_log"] + WX
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[cols].corr(method="spearman"), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Spearman correlation")
    savefig("eda_corr.png")

    # RQ1: lagged cross-correlation fire -> PM2.5 in the stubble-burning season (Oct 15 - Nov 30)
    season = df[(df.index.month.isin([10, 11])) & ~((df.index.month == 10) & (df.index.day < 15))]
    lags = range(0, 11)
    cc = [season["pm25_t"].corr(df["fire_n"].shift(k).reindex(season.index), method="spearman") for k in lags]
    # weather-adjusted (partial) version: remove same-day weather from both series first,
    # so shared seasonality/meteorology does not masquerade as a fire effect
    Xw = season[["temp", "rh", "wind", "nw_wind", "pressure", "rain"]].values
    def _res(s):
        s = np.asarray(s, float)
        return s - LinearRegression().fit(Xw, s).predict(Xw)
    pm_res = pd.Series(_res(season["pm25_t"]))
    pcc = [pm_res.corr(pd.Series(_res(df["fire_n"].shift(k).reindex(season.index))), method="spearman") for k in lags]
    x = np.arange(len(cc))
    plt.figure(figsize=(8, 4))
    plt.bar(x - .2, cc, .4, label="raw")
    plt.bar(x + .2, pcc, .4, label="weather-adjusted")
    plt.xlabel("fire lag (days)")
    plt.ylabel("Spearman r with PM2.5")
    plt.legend()
    plt.title("RQ1: lagged fire-PM2.5 correlation, Oct15-Nov30")
    savefig("rq1_lag_correlation.png")
    print("\nRQ1 raw lag correlations     :", dict(zip(lags, np.round(cc, 3))))
    print("RQ1 weather-adjusted (partial):", dict(zip(lags, np.round(pcc, 3))))

    # fire vs PM2.5 by wind regime
    season = season.assign(nw_regime=np.where(season["nw_wind"] > 0, "NW wind", "other wind"))
    plt.figure(figsize=(6, 5))
    sns.scatterplot(data=season, x="fire_roll3", y="pm25_t", hue="nw_regime", alpha=.7)
    plt.title("PM2.5 vs 3-day mean fires, by wind regime")
    savefig("rq1_fire_vs_pm25_by_wind.png")


# --------------------------------------------------------------------------- #
# 3b. UNSUPERVISED: PCA, K-means, hierarchical clustering
# --------------------------------------------------------------------------- #
def run_unsupervised(df):
    print("\n=== UNSUPERVISED (PCA / K-means / Hierarchical) ===")
    cols = ["pm25_t", "temp", "rh", "rain", "pressure", "wind", "nw_wind", "fire_roll3_log"]
    d = df[cols].dropna()
    Z = StandardScaler().fit_transform(d)

    # PCA
    pca = PCA().fit(Z)
    ev = pca.explained_variance_ratio_
    print("PCA explained variance ratio:", np.round(ev, 3), "| cumulative:", np.round(np.cumsum(ev), 3))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(range(1, len(ev) + 1), ev)
    ax[0].plot(range(1, len(ev) + 1), np.cumsum(ev), "ro-")
    ax[0].set_title("PCA scree plot (bars) + cumulative (red)")
    ax[0].set_xlabel("component")
    scores = pca.transform(Z)
    sc = ax[1].scatter(scores[:, 0], scores[:, 1], c=d.index.month, cmap="twilight", s=8)
    plt.colorbar(sc, ax=ax[1], label="month")
    ax[1].set_xlabel("PC1")
    ax[1].set_ylabel("PC2")
    ax[1].set_title("Days in PC1-PC2 space")
    savefig("unsup_pca.png")
    pd.DataFrame(pca.components_[:3].T, index=cols, columns=["PC1", "PC2", "PC3"]).round(3)\
        .to_csv(os.path.join(OUT_DIR, "pca_loadings.csv"))

    # K-means: elbow + silhouette
    ks = range(2, 9)
    inertia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(Z, km.labels_))
    best_k = list(ks)[int(np.argmax(sil))]
    print("Silhouette by k:", dict(zip(ks, np.round(sil, 3))), "-> chosen k =", best_k)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(list(ks), inertia, "o-")
    ax[0].set_title("Elbow (inertia)")
    ax[1].plot(list(ks), sil, "o-")
    ax[1].set_title("Silhouette")
    savefig("unsup_kmeans_selection.png")

    km = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit(Z)
    d = d.assign(cluster=km.labels_)
    prof = d.groupby("cluster")[cols].mean().round(2)
    prof["n_days"] = d.groupby("cluster").size()
    print("\nCluster profiles (original units):\n", prof)
    prof.to_csv(os.path.join(OUT_DIR, "kmeans_profiles.csv"))
    ct = pd.crosstab(d.index.month, d["cluster"], normalize="index").round(2)
    ct.plot(kind="bar", stacked=True, figsize=(9, 4), title="Share of each K-means regime by month")
    savefig("unsup_cluster_by_month.png")

    # Hierarchical (Ward)
    from scipy.cluster.hierarchy import dendrogram, linkage
    L = linkage(Z, method="ward")
    plt.figure(figsize=(10, 4))
    dendrogram(L, truncate_mode="lastp", p=25, no_labels=True)
    plt.title("Hierarchical clustering (Ward linkage, truncated)")
    savefig("unsup_dendrogram.png")


# --------------------------------------------------------------------------- #
# 4. MODELLING
# --------------------------------------------------------------------------- #
def tune(model, grid, X, y, scoring):
    gs = GridSearchCV(model, grid, cv=TimeSeriesSplit(n_splits=4), scoring=scoring, n_jobs=-1)
    gs.fit(X, y)
    return gs.best_estimator_, gs.best_params_, gs.best_score_


def reg_metrics(y, p):
    return dict(RMSE=np.sqrt(mean_squared_error(y, p)), MAE=mean_absolute_error(y, p), R2=r2_score(y, p))


def regression_models(n_features):
    pcs = [k for k in (3, 5, 8, 12, 16, 20) if k <= n_features]
    return {
        "MLR": (make_pipeline(StandardScaler(), LinearRegression()), {}),
        "Ridge": (make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": [0.1, 1, 10, 100, 1000, 10000]}),
        "Lasso": (make_pipeline(StandardScaler(), Lasso(max_iter=20000)),
                  {"lasso__alpha": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]}),
        "PCR": (make_pipeline(StandardScaler(), PCA(), LinearRegression()), {"pca__n_components": pcs}),
        "RandomForest": (RandomForestRegressor(random_state=SEED, n_jobs=-1),
                         {"n_estimators": [300], "max_depth": [4, 6, 10, None], "min_samples_leaf": [1, 3, 10]}),
        "ANN": (make_pipeline(StandardScaler(), MLPRegressor(max_iter=3000, random_state=SEED)),
                {"mlpregressor__hidden_layer_sizes": [(16,), (32, 16), (64, 32)],
                 "mlpregressor__alpha": [1e-3, 1e-1, 1.0, 10.0]}),
    }


def block_bootstrap_idx(n, B=1000, block=7, seed=SEED):
    """Moving-block bootstrap indices (daily data are autocorrelated, so resample blocks of days)."""
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(B, nb))
    return (starts[:, :, None] + np.arange(block)).reshape(B, -1)[:, :n]


def regression_experiments(tr, te):
    print("\n=== REGRESSION (next-day PM2.5) ===")
    ytr_log, yte = np.log1p(tr["target"]), te["target"].values
    rows, preds, fitted = [], {}, {}
    pers = te["pm25_t"].values
    rows.append(dict(model="Persistence", features="pm25_t", **reg_metrics(yte, pers)))
    preds[("Persistence", "-")] = pers
    print("Persistence baseline:", {k: round(v, 2) for k, v in reg_metrics(yte, pers).items()})
    seasonal = te.index.month.isin([10, 11, 12, 1])
    for fs_name, cols in FEATURE_SETS.items():
        for m_name, (mdl, grid) in regression_models(len(cols)).items():
            best, params, cv = tune(mdl, grid, tr[cols], ytr_log, "neg_root_mean_squared_error")
            p = np.expm1(best.predict(te[cols]))
            r = reg_metrics(yte, p)
            rows.append(dict(model=m_name, features=fs_name, **r,
                             RMSE_OctJan=reg_metrics(yte[seasonal], p[seasonal])["RMSE"],
                             cv_rmse_log=-cv, params=str(params)))
            preds[(m_name, fs_name)], fitted[(m_name, fs_name)] = p, best
            print(f"{m_name:13s} {fs_name:22s} RMSE={r['RMSE']:.1f} MAE={r['MAE']:.1f} R2={r['R2']:.3f}")
    res = pd.DataFrame(rows).round(3)
    res.to_csv(os.path.join(OUT_DIR, "regression_results.csv"), index=False)

    C, A = "C_base+weather+fire", "A_base(AR+calendar)"
    # model selection by TRAIN cross-validation (not by test score)
    best_m = res[res["features"] == C].sort_values("cv_rmse_log").iloc[0]["model"]
    print(f"\nBest model by time-series CV on feature set C: {best_m}")

    # block bootstrap: CI for RMSE and paired RMSE difference (A - C)
    idx = block_bootstrap_idx(len(yte))
    rm = lambda p: np.sqrt(((yte[idx] - p[idx]) ** 2).mean(axis=1))
    B = "B_base+weather"
    ci = lambda x: np.percentile(x, [2.5, 97.5]).round(2)
    rA, rC, rP = rm(preds[(best_m, A)]), rm(preds[(best_m, C)]), rm(pers)
    print(f"Bootstrap 95% CI RMSE | persistence {ci(rP)} | {best_m}-A {ci(rA)} | {best_m}-C {ci(rC)}")
    eff = []
    for m in regression_models(5):                    # names only
        ra, rb, rc = rm(preds[(m, A)]), rm(preds[(m, B)]), rm(preds[(m, C)])
        eff.append(dict(model=m,
                        weather_gain_A_minus_B=np.mean(ra - rb), weather_CI=str(ci(ra - rb)),
                        fire_gain_B_minus_C=np.mean(rb - rc), fire_CI=str(ci(rb - rc))))
    vs = []
    for (m, fs), p in preds.items():
        if m == "Persistence":
            continue
        d = rP - rm(p)                                   # positive = model beats persistence
        vs.append(dict(model=m, features=fs, rmse_gain_vs_persistence=d.mean(), CI=str(ci(d)),
                       significant=bool(np.percentile(d, 2.5) > 0)))
    vs = pd.DataFrame(vs).round(2)
    vs.to_csv(os.path.join(OUT_DIR, "vs_persistence_bootstrap.csv"), index=False)
    print("\nPaired bootstrap RMSE gain vs persistence (positive = better):\n", vs.to_string(index=False))
    eff = pd.DataFrame(eff).round(2)
    print("\nPaired block-bootstrap RMSE gains (positive = helps). weather = A->B, fire = B->C:\n", eff.to_string(index=False))
    eff.to_csv(os.path.join(OUT_DIR, "feature_effect_bootstrap.csv"), index=False)
    pd.DataFrame({"persistence": rP, f"{best_m}_A": rA, f"{best_m}_C": rC}).describe().round(2)\
        .to_csv(os.path.join(OUT_DIR, "bootstrap_rmse.csv"))

    # plots
    plt.figure(figsize=(13, 4))
    plt.plot(te.index, yte, color="k", lw=.8, label="actual")
    plt.plot(te.index, preds[(best_m, A)], lw=.8, alpha=.8, label=f"{best_m} (A: base)")
    plt.plot(te.index, preds[(best_m, C)], lw=.8, alpha=.8, label=f"{best_m} (C: +weather+fire)")
    plt.legend()
    plt.title("Test set: next-day PM2.5")
    savefig("reg_pred_vs_actual.png")

    cols = FEATURE_SETS[C]
    lasso = fitted[("Lasso", C)]
    coef = pd.Series(lasso.named_steps["lasso"].coef_, index=cols).sort_values()
    coef.plot.barh(figsize=(7, 6), title="Lasso coefficients (standardised, log-PM2.5 scale), set C")
    savefig("reg_lasso_coefficients.png")
    coef.sort_values(key=abs, ascending=False).to_csv(os.path.join(OUT_DIR, "lasso_coefficients.csv"))
    print("Lasso zeroed-out features:", list(coef[coef == 0].index))

    rf = fitted[("RandomForest", C)]
    pi = permutation_importance(rf, te[cols], np.log1p(yte), n_repeats=20, random_state=SEED,
                                scoring="neg_root_mean_squared_error")
    imp = pd.Series(pi.importances_mean, index=cols).sort_values()
    imp.plot.barh(figsize=(7, 6), title="Permutation importance (Random Forest, set C, test)")
    savefig("reg_permutation_importance.png")
    imp.sort_values(ascending=False).to_csv(os.path.join(OUT_DIR, "permutation_importance.csv"))

    resid = yte - preds[(best_m, C)]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(resid, bins=40, ax=ax[0]).set_title("Residuals")
    ax[1].scatter(preds[(best_m, C)], resid, s=6)
    ax[1].axhline(0, color="r")
    ax[1].set_title("Residual vs predicted (heteroscedasticity check)")
    savefig("reg_residuals.png")

    # bias-variance illustration: train vs test RMSE per model (set C)
    bv = []
    for m in regression_models(len(cols)):
        f = fitted[(m, C)]
        bv.append(dict(model=m,
                       train_RMSE=reg_metrics(tr["target"].values, np.expm1(f.predict(tr[cols])))["RMSE"],
                       test_RMSE=reg_metrics(yte, preds[(m, C)])["RMSE"]))
    bv = pd.DataFrame(bv).round(2)
    bv.to_csv(os.path.join(OUT_DIR, "train_vs_test_rmse.csv"), index=False)
    bv.set_index("model").plot.bar(figsize=(8, 4), title="Train vs test RMSE (set C): overfitting / bias-variance")
    savefig("reg_train_vs_test.png")
    return res


def classification_models():
    return {
        "LogReg": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
                   {"logisticregression__C": [0.01, 0.1, 1, 10, 100]}),
        "QDA": (make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis()),
                {"quadraticdiscriminantanalysis__reg_param": [0.1, 0.3, 0.5, 0.7, 0.9, 0.99]}),
        "SVM": (make_pipeline(StandardScaler(), SVC(probability=True, class_weight="balanced", random_state=SEED)),
                {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.001]}),
        "RandomForest": (RandomForestClassifier(random_state=SEED, n_jobs=-1, class_weight="balanced"),
                         {"n_estimators": [300], "max_depth": [4, 6, 10, None], "min_samples_leaf": [1, 3, 10]}),
        "ANN": (make_pipeline(StandardScaler(), MLPClassifier(max_iter=3000, random_state=SEED)),
                {"mlpclassifier__hidden_layer_sizes": [(16,), (32, 16), (64, 32)],
                 "mlpclassifier__alpha": [1e-3, 1e-1, 1.0, 10.0]}),
    }


def classification_experiments(tr, te):
    print(f"\n=== CLASSIFICATION (next-day PM2.5 >= {SEVERE_THRESHOLD}) ===")
    print("Class balance train/test:", round(tr["severe_next"].mean(), 3), round(te["severe_next"].mean(), 3))
    ytr, yte = tr["severe_next"].astype(int), te["severe_next"].astype(int)
    rows, probas = [], {}
    pb = (te["pm25_t"] >= SEVERE_THRESHOLD).astype(int)      # persistence baseline
    rows.append(dict(model="Persistence", features="pm25_t", precision=precision_score(yte, pb),
                     recall=recall_score(yte, pb), F1=f1_score(yte, pb)))
    for fs_name, cols in FEATURE_SETS.items():
        for m_name, (mdl, grid) in classification_models().items():
            best, params, cv = tune(mdl, grid, tr[cols], ytr, "roc_auc")
            pr = best.predict_proba(te[cols])[:, 1]
            pred = (pr >= 0.5).astype(int)
            rows.append(dict(model=m_name, features=fs_name, precision=precision_score(yte, pred),
                             recall=recall_score(yte, pred), F1=f1_score(yte, pred),
                             ROC_AUC=roc_auc_score(yte, pr), PR_AUC=average_precision_score(yte, pr),
                             cv_auc=cv, params=str(params)))
            probas[(m_name, fs_name)] = pr
            print(f"{m_name:13s} {fs_name:22s} P={rows[-1]['precision']:.2f} R={rows[-1]['recall']:.2f} "
                  f"F1={rows[-1]['F1']:.3f} AUC={rows[-1]['ROC_AUC']:.3f}")
    res = pd.DataFrame(rows).round(3)
    res.to_csv(os.path.join(OUT_DIR, "classification_results.csv"), index=False)

    C, A, B = "C_base+weather+fire", "A_base(AR+calendar)", "B_base+weather"
    # paired block bootstrap: does weather/fire change AUC? does the model beat persistence on F1?
    idx = block_bootstrap_idx(len(yte), B=500)
    yv, pbv = yte.values, pb.values
    ci = lambda x: np.percentile(x, [2.5, 97.5]).round(3)
    auc = lambda p: np.array([roc_auc_score(yv[i], p[i]) for i in idx])
    f1p = np.array([f1_score(yv[i], pbv[i]) for i in idx])
    brow = []
    for m in classification_models():
        aA, aB, aC = auc(probas[(m, A)]), auc(probas[(m, B)]), auc(probas[(m, C)])
        f1c = np.array([f1_score(yv[i], (probas[(m, C)][i] >= .5).astype(int)) for i in idx])
        brow.append(dict(model=m, weather_dAUC_B_minus_A=(aB - aA).mean(), weather_CI=str(ci(aB - aA)),
                         fire_dAUC_C_minus_B=(aC - aB).mean(), fire_CI=str(ci(aC - aB)),
                         dF1_vs_persistence_setC=(f1c - f1p).mean(), F1_CI=str(ci(f1c - f1p))))
    brow = pd.DataFrame(brow).round(3)
    brow.to_csv(os.path.join(OUT_DIR, "classification_bootstrap.csv"), index=False)
    print("\nClassification paired block-bootstrap:\n", brow.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 6))
    for m in classification_models():
        RocCurveDisplay.from_predictions(yte, probas[(m, C)], name=m, ax=ax)
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_title("ROC curves, feature set C (test)")
    savefig("cls_roc_all_models.png")

    best_m = res[res["features"] == C].sort_values("cv_auc").iloc[-1]["model"]   # chosen by train CV
    print(f"\nBest classifier by time-series CV on set C: {best_m}")
    fig, ax = plt.subplots(figsize=(5, 5))
    for fs in (A, C):
        RocCurveDisplay.from_predictions(yte, probas[(best_m, fs)], name=f"{best_m} {fs}", ax=ax)
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_title("Does weather+fire help? ROC (test)")
    savefig("cls_roc_ablation.png")
    cm = confusion_matrix(yte, (probas[(best_m, C)] >= .5).astype(int))
    plt.figure(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.xlabel("predicted")
    plt.ylabel("actual")
    plt.title(f"Confusion matrix: {best_m} (set C)")
    savefig("cls_confusion.png")
    return res


# --------------------------------------------------------------------------- #
# 5. MAIN
# --------------------------------------------------------------------------- #
def main():
    air = load_air()
    wx = daily_weather(fetch_weather_hourly())
    fires = fetch_fires_daily()
    df = build_dataset(air, wx, fires)
    df.to_csv(os.path.join(OUT_DIR, "modelling_dataset.csv"))
    run_eda(df, air)
    run_unsupervised(df)

    all_cols = sorted(set(sum(FEATURE_SETS.values(), [])))
    data = df.dropna(subset=all_cols + ["target"])
    tr, te = data[data.index < SPLIT_DATE], data[data.index >= SPLIT_DATE]
    print(f"\nTrain: {len(tr)} days ({tr.index.min().date()}->{tr.index.max().date()}) | "
          f"Test: {len(te)} days ({te.index.min().date()}->{te.index.max().date()})")
    regression_experiments(tr, te)
    classification_experiments(tr, te)
    print("\nDone. See", OUT_DIR)


if __name__ == "__main__":
    main()
