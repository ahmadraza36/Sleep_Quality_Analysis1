"""
Single source of truth for model training, FastAPI backend, retraining, and dashboard.
"""
import os

MODEL_PATH = "sleep_predictor_rf.pkl"
META_PATH = "model_meta.json"
DB_NAME = "telemetry.db"
SENSOR_CSV_PATH = "SENSORDATA.csv"
IMPORTANCE_CHART_PATH = "feature_importance.png"

# API key from environment (defaults to dev key for local testing)
API_KEY = os.getenv("SLEEP_API_KEY", "dev-key-change-me")

# Exact feature order used across training, inference, and retraining
FEATURES = [
    "late_screen_mins",
    "night_unlocks",
    "daily_steps",
    "active_caffeine_bedtime_mg",
    "motion_variance",
    "ambient_lux",
]

# (min, max) bounds for feature clipping and API input validation
BOUNDS = {
    "late_screen_mins": (0.0, 240.0),
    "night_unlocks": (0, 20),
    "daily_steps": (0.0, 30000.0),
    "active_caffeine_bedtime_mg": (0.0, 250.0),
    "motion_variance": (0.0, 3.0),
    "ambient_lux": (0.0, 500.0),
}

# Caffeine pharmacokinetics constants
MAX_SINGLE_DOSE_MG = 600.0
CAFFEINE_HALF_LIFE_HOURS = 5.5
HALF_LIFE_RANGE = (2.0, 12.0)
ABSORPTION_RATE_PER_HOUR = 5.0

# Personalization & retraining settings
MIN_FEEDBACK_FOR_PERSONALIZATION = int(os.getenv("MIN_FEEDBACK", "14"))
SHRINKAGE_K = 5
GOOD_SLEEP_THRESHOLD = 7.0