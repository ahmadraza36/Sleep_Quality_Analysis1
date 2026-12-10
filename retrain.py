"""
Retrains the Random Forest sleep predictor combining synthetic/baseline data
with real user ratings from SQLite feedback, saving only if CV MAE improves
(unless --force is passed).
"""
import argparse
import json
import os
import pickle
import shutil
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

from config import BOUNDS, DB_NAME, FEATURES, META_PATH, MODEL_PATH
from train_model import generate_data

REAL_WEIGHT = 5.0
MIN_REAL = 20


def load_real() -> pd.DataFrame:
    if not os.path.exists(DB_NAME):
        return pd.DataFrame(columns=FEATURES + ["sleep_score"])
    conn = sqlite3.connect(DB_NAME, timeout=10.0)
    try:
        df = pd.read_sql_query(
            """
            SELECT p.late_screen_mins, p.night_unlocks, p.daily_steps,
                   p.active_caffeine_mg AS active_caffeine_bedtime_mg,
                   p.motion_variance, p.ambient_lux, f.actual_score AS sleep_score
            FROM feedback f
            JOIN daily_predictions p ON p.id = f.prediction_id
            """,
            conn,
        )
    finally:
        conn.close()
    return df


def make_model() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="Save even if CV MAE does not beat old MAE")
    args = ap.parse_args()

    real = load_real()
    print(f"Real labeled samples: {len(real)}")
    if len(real) < MIN_REAL:
        print(f"Need at least {MIN_REAL} feedback samples before retraining.")
        return

    syn = generate_data()
    X_syn, y_syn = syn[FEATURES], syn["sleep_score"]
    X_real, y_real = real[FEATURES], real["sleep_score"]

    with open(MODEL_PATH, "rb") as f:
        old_model = pickle.load(f)
    old_mae = float(mean_absolute_error(y_real, old_model.predict(X_real)))

    kf = KFold(n_splits=min(5, len(real)), shuffle=True, random_state=42)
    fold_maes = []
    for tr, te in kf.split(X_real):
        X_tr = pd.concat([X_syn, X_real.iloc[tr]], ignore_index=True)
        y_tr = pd.concat([y_syn, y_real.iloc[tr]], ignore_index=True)
        w_tr = np.r_[np.ones(len(X_syn)), np.full(len(tr), REAL_WEIGHT)]
        mdl = make_model().fit(X_tr, y_tr, sample_weight=w_tr)
        fold_maes.append(mean_absolute_error(y_real.iloc[te], mdl.predict(X_real.iloc[te])))

    new_mae = float(np.mean(fold_maes))
    print(f"Old model MAE on real data : {old_mae:.4f}")
    print(f"New model CV-MAE on real   : {new_mae:.4f}")

    if new_mae >= old_mae and not args.force:
        print("New model did not improve MAE; skipping save (use --force to override).")
        return

    X_all = pd.concat([X_syn, X_real], ignore_index=True)
    y_all = pd.concat([y_syn, y_real], ignore_index=True)
    w_all = np.r_[np.ones(len(X_syn)), np.full(len(real), REAL_WEIGHT)]
    final_model = make_model().fit(X_all, y_all, sample_weight=w_all)

    if os.path.exists(MODEL_PATH):
        shutil.copy(MODEL_PATH, MODEL_PATH + ".bak")
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(final_model, f)

    meta = {
        "version": datetime.now().strftime("%Y%m%d-%H%M%S"),
        "model": "RandomForestRegressor",
        "features": FEATURES,
        "bounds": {k: list(v) for k, v in BOUNDS.items()},
        "data": "synthetic+real_feedback",
        "n_synthetic": len(syn),
        "n_real": len(real),
        "real_weight": REAL_WEIGHT,
        "old_mae_on_real": round(old_mae, 4),
        "new_cv_mae_on_real": round(new_mae, 4),
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved updated model -> {MODEL_PATH} (backup: {MODEL_PATH}.bak)")
    print("Call POST /api/admin/reload-model or restart Uvicorn to load it.")


if __name__ == "__main__":
    main()