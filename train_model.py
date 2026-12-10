"""
Trains the primary Random Forest sleep quality model, evaluates it with 5-fold CV
and a hold-out test split, and saves model artifacts + metadata.
"""
import json
import os
import pickle
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split

from config import (
    BOUNDS,
    FEATURES,
    IMPORTANCE_CHART_PATH,
    META_PATH,
    MODEL_PATH,
    SENSOR_CSV_PATH,
)

SEED = 42
N_SAMPLES = 2000


def _load_real_sensor_pools(csv_path: str, rng: np.random.Generator):
    """Extract nighttime motion variance and ambient lux from SENSORDATA.csv if available."""
    if not os.path.exists(csv_path):
        return None, None

    try:
        df = pd.read_csv(csv_path)
        df["datetime"] = pd.to_datetime(df["Date_time"], errors="coerce")
        df["hour"] = df["datetime"].dt.hour
        night_df = df[(df["hour"] >= 22) | (df["hour"] <= 7)].copy()
        if night_df.empty:
            return None, None

        night_df["acc_mag"] = np.sqrt(
            night_df["ACCELEROMETER_X"] ** 2
            + night_df["ACCELEROMETER_Y"] ** 2
            + night_df["ACCELEROMETER_Z"] ** 2
        )
        night_df["date_str"] = night_df["datetime"].dt.date
        grouped = (
            night_df.groupby(["UID", "date_str"])
            .agg(
                motion_variance=("acc_mag", "var"),
                ambient_lux=("Light_v", "mean"),
                samples=("acc_mag", "count"),
            )
            .reset_index()
        )
        grouped = grouped[grouped["samples"] >= 5].dropna(subset=["motion_variance", "ambient_lux"])
        if grouped.empty:
            return None, None

        return grouped["motion_variance"].to_numpy(), grouped["ambient_lux"].to_numpy()
    except Exception as exc:
        print(f"Warning: could not parse '{csv_path}' ({exc}). Using synthetic sensor distributions.")
        return None, None


def generate_data(n: int = N_SAMPLES, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    stress = rng.normal(0, 1, n)

    late_screen = np.clip(rng.gamma(2.0, 25.0, n) + 15.0 * stress, *BOUNDS["late_screen_mins"])
    night_unlocks = np.clip(rng.poisson(0.5 + late_screen / 40.0), *BOUNDS["night_unlocks"])
    daily_steps = np.clip(rng.lognormal(mean=8.9, sigma=0.5, size=n), *BOUNDS["daily_steps"])
    caffeine = np.clip(rng.gamma(2.0, 25.0, n) + 10.0 * stress, *BOUNDS["active_caffeine_bedtime_mg"])

    motion_pool, lux_pool = _load_real_sensor_pools(SENSOR_CSV_PATH, rng)
    if motion_pool is not None and lux_pool is not None:
        idx = rng.integers(0, len(motion_pool), size=n)
        motion_variance = motion_pool[idx] + rng.exponential(0.02, size=n) + 0.002 * caffeine
        ambient_lux = lux_pool[idx] + rng.normal(0.0, 2.0, size=n)
    else:
        motion_variance = rng.gamma(2.0, 0.2, n) + 0.003 * caffeine + 0.02 * night_unlocks
        ambient_lux = rng.lognormal(mean=np.log(10.0), sigma=1.0, size=n)

    motion_variance = np.clip(motion_variance, *BOUNDS["motion_variance"])
    ambient_lux = np.clip(ambient_lux, *BOUNDS["ambient_lux"])

    screen_pen = 0.012 * late_screen * (1.0 + caffeine / 200.0)
    caffeine_pen = 0.010 * caffeine
    unlock_pen = 0.10 * night_unlocks
    motion_pen = 0.70 * (motion_variance ** 1.3)
    lux_pen = 0.60 * np.log1p(ambient_lux / 20.0)
    steps_bonus = 1.50 * (1.0 - np.exp(-daily_steps / 6000.0))
    overtrain = 0.50 * np.maximum(0.0, daily_steps - 20000.0) / 10000.0
    noise = rng.normal(0.0, 0.30, size=n)

    score = np.clip(
        8.0 - screen_pen - caffeine_pen - unlock_pen - motion_pen - lux_pen + steps_bonus - overtrain + noise,
        1.0,
        10.0,
    )

    return pd.DataFrame({
        "late_screen_mins": late_screen,
        "night_unlocks": night_unlocks,
        "daily_steps": daily_steps,
        "active_caffeine_bedtime_mg": caffeine,
        "motion_variance": motion_variance,
        "ambient_lux": ambient_lux,
        "sleep_score": score,
    })


def main():
    df = generate_data()
    X = df[FEATURES]
    y = df["sleep_score"]

    candidates = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_leaf=3, random_state=SEED, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=SEED
        ),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"r2": "r2", "mae": "neg_mean_absolute_error", "mse": "neg_mean_squared_error"}

    cv_results = {}
    print("=== 5-Fold Cross-Validation ===")
    for name, mdl in candidates.items():
        res = cross_validate(mdl, X, y, cv=kf, scoring=scoring)
        cv_results[name] = {
            "r2_mean": round(float(res["test_r2"].mean()), 4),
            "r2_std": round(float(res["test_r2"].std()), 4),
            "mae_mean": round(float(-res["test_mae"].mean()), 4),
            "mae_std": round(float(res["test_mae"].std()), 4),
            "rmse_mean": round(float(np.sqrt(-res["test_mse"]).mean()), 4),
        }
        r = cv_results[name]
        print(f"{name:18s} | R2: {r['r2_mean']:.3f} +/- {r['r2_std']:.3f} | MAE: {r['mae_mean']:.3f}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    model = RandomForestRegressor(
        n_estimators=200, max_depth=10, min_samples_leaf=3, random_state=SEED, n_jobs=-1
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    holdout = {
        "r2": round(float(r2_score(y_test, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
        "mse": round(float(mean_squared_error(y_test, y_pred)), 4),
    }
    print(f"\nHold-out -> R2: {holdout['r2']:.4f}, MAE: {holdout['mae']:.4f}, MSE: {holdout['mse']:.4f}")

    importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=False)

    plt.figure(figsize=(8, 4.5))
    plt.barh(importance_df["Feature"], importance_df["Importance"], color="#6366f1")
    plt.xlabel("Importance Score")
    plt.title("Feature Importance (Random Forest)")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(IMPORTANCE_CHART_PATH, dpi=150)
    plt.close()

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    has_sensor_csv = os.path.exists(SENSOR_CSV_PATH)
    meta = {
        "version": datetime.now().strftime("%Y%m%d-%H%M%S"),
        "model": "RandomForestRegressor",
        "features": FEATURES,
        "bounds": {k: list(v) for k, v in BOUNDS.items()},
        "data": "sensordata_augmented_synthetic" if has_sensor_csv else "synthetic",
        "n_samples": len(df),
        "cv_results": cv_results,
        "holdout": holdout,
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved model -> {MODEL_PATH}, metadata -> {META_PATH}, chart -> {IMPORTANCE_CHART_PATH}")


if __name__ == "__main__":
    main()