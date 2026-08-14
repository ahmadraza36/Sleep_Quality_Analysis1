import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import shap

# Set random seed for reproducibility
np.random.seed(42)

# 1. CAFFEINE DECAY FUNCTION
def compute_active_caffeine(dose_mg, hours_before_bed, half_life=5.5):
    """
    Computes active caffeine at bedtime using biological half-life decay.
    C(t) = C0 * (0.5)^(t / t_half)
    """
    if hours_before_bed <= 0:
        return 0.0
    return dose_mg * (0.5 ** (hours_before_bed / half_life))

# 2. SYNTHETIC DATASET GENERATION
N_SAMPLES = 1000

# Telemetry features
late_screen_mins = np.random.uniform(0, 180, N_SAMPLES)      # 0 to 3 hours after 10 PM
night_unlocks = np.random.poisson(lam=8, size=N_SAMPLES)     # Lock screen unlocks
daily_steps = np.random.normal(loc=7500, scale=2500, size=N_SAMPLES)
daily_steps = np.clip(daily_steps, 1000, 20000)

# Simulate caffeine inputs (Dose + Hours before bedtime)
caffeine_doses = np.random.choice([0, 80, 150, 200, 300], size=N_SAMPLES, p=[0.2, 0.3, 0.3, 0.15, 0.05])
hours_before_bed = np.random.uniform(1, 12, N_SAMPLES)

active_caffeine_bedtime = np.array([
    compute_active_caffeine(dose, h) for dose, h in zip(caffeine_doses, hours_before_bed)
])

# Ground Truth Formula with physiological noise
# Baseline Sleep Quality = 9.0
# Deductions: Late Screen (-0.015/min), Unlocks (-0.1/unlock), Active Caffeine (-0.025/mg)
# Bonus: Steps (+0.00015/step)
sleep_quality = (
    9.0 
    - (0.018 * late_screen_mins)
    - (0.12 * night_unlocks)
    - (0.022 * active_caffeine_bedtime)
    + (0.00012 * daily_steps)
    + np.random.normal(0, 0.4, N_SAMPLES) # Natural variance
)

# Clip score between 1.0 and 10.0
sleep_quality = np.clip(sleep_quality, 1.0, 10.0)

# Construct Pandas DataFrame
df = pd.DataFrame({
    'late_screen_mins': late_screen_mins,
    'night_unlocks': night_unlocks,
    'daily_steps': daily_steps,
    'active_caffeine_bedtime_mg': active_caffeine_bedtime,
    'sleep_quality_score': sleep_quality
})

print("Dataset Preview:")
print(df.head())

# 3. MODEL TRAINING & EVALUATION
X = df[['late_screen_mins', 'night_unlocks', 'daily_steps', 'active_caffeine_bedtime_mg']]
y = df['sleep_quality_score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "XGBoost": xgb.XGBRegressor(n_estimators=100, learning_rate=0.08, random_state=42)
}

results = []

print("\n--- Model Evaluation Results ---")
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    
    results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2 Score": r2})
    print(f"{name} -> MAE: {mae:.3f} | RMSE: {rmse:.3f} | R2 Score: {r2:.3f}")

# Save best model (XGBoost / Random Forest) to disk
with open("sleep_predictor_rf.pkl", "wb") as f:
    pickle.dump(models["Random Forest"], f)
print("\nBest Model Saved to 'sleep_predictor_rf.pkl'")

# 4. EXPLAINABLE AI (SHAP) ANALYSIS
rf_model = models["Random Forest"]
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer(X_test)

# Plot & Save SHAP Summary
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, show=False)
plt.title("SHAP Feature Impact on Sleep Quality Score", fontsize=14)
plt.tight_layout()
plt.savefig("shap_summary_plot.png", dpi=300)
print("SHAP Summary Plot saved to 'shap_summary_plot.png'")
plt.close()