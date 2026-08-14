import math
import pickle
import sqlite3
import time
from datetime import datetime
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd

# ==========================================
# FASTAPI APP INITIALIZATION
# ==========================================
app = FastAPI(
    title="Sleep Quality Telemetry & Recommendation API",
    description="Backend service for caffeine decay tracking, passive telemetry analysis, ML sleep score prediction, and actionable tips.",
    version="1.0.0"
)

# ==========================================
# ML MODEL LOADING
# ==========================================
MODEL_PATH = "sleep_predictor_rf.pkl"
try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    print(f"✓ Successfully loaded model artifact from '{MODEL_PATH}'")
except Exception as e:
    print(f"❌ Warning: Could not load '{MODEL_PATH}': {e}")
    model = None

# ==========================================
# DATABASE INITIALIZATION (SQLite)
# ==========================================
DB_NAME = "telemetry.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    # Table 1: Caffeine Consumption Logs
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS caffeine_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            dose_mg REAL,
            timestamp REAL
        )
    """)
    
    # Table 2: Daily Telemetry & Predictions History
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS daily_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            date TEXT,
            late_screen_mins REAL,
            night_unlocks INTEGER,
            daily_steps REAL,
            active_caffeine_mg REAL,
            predicted_score REAL
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ==========================================
# HELPER FUNCTIONS
# ==========================================
def calculate_active_caffeine(user_id: str, bedtime_ts: float, half_life_hours: float = 5.5) -> float:
    """Queries logs from the last 24h and applies exponential decay: C(t) = C0 * (0.5)^(t / t_half)"""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    start_ts = bedtime_ts - (24 * 3600)
    cursor.execute(
        "SELECT dose_mg, timestamp FROM caffeine_logs WHERE user_id = ? AND timestamp >= ? AND timestamp <= ?",
        (user_id, start_ts, bedtime_ts)
    )
    logs = cursor.fetchall()
    conn.close()

    total_active_mg = 0.0
    for dose_mg, intake_ts in logs:
        hours_before_bed = (bedtime_ts - intake_ts) / 3600.0
        if hours_before_bed > 0:
            remaining_mg = dose_mg * (0.5 ** (hours_before_bed / half_life_hours))
            total_active_mg += remaining_mg

    return round(total_active_mg, 2)

def generate_sleep_recommendations(late_screen_mins: float, night_unlocks: int, daily_steps: float, active_caffeine: float, score: float) -> list[str]:
    """Generates personalized actionable improvement tips based on telemetry thresholds."""
    tips = []

    # 1. Caffeine feedback
    if active_caffeine > 50:
        tips.append(f"High caffeine lingering ({active_caffeine} mg). Avoid caffeine after 2:00 PM.")
    elif active_caffeine > 20:
        tips.append(f"Moderate caffeine remaining ({active_caffeine} mg). Consider switching to chamomile or herbal tea in the late afternoon.")

    # 2. Screen time feedback
    if late_screen_mins > 60:
        tips.append(f"High late-night screen usage ({int(late_screen_mins)} mins). Enable Night Shift/Blue Light Filter or set a app timer past 9 PM.")
    elif late_screen_mins > 30:
        tips.append("Try replacing 15 minutes of late-night scrolling with reading or listening to calm music before bed.")

    # 3. Physical activity feedback
    if daily_steps < 5000:
        tips.append(f"Low daily movement ({int(daily_steps)} steps). Increasing light daytime movement boosts night sleep pressure.")

    # 4. Nighttime disruptions
    if night_unlocks > 5:
        tips.append(f"Frequent phone unlocks overnight ({night_unlocks} times). Use Do Not Disturb mode or keep your phone out of reach.")

    # Default reinforcement
    if not tips or score >= 8.5:
        tips.append("Excellent telemetry habits today! Keep up this routine for optimal sleep recovery.")

    return tips

# ==========================================
# REQUEST / RESPONSE SCHEMAS
# ==========================================
class CaffeineRequest(BaseModel):
    user_id: str
    dose_mg: float
    timestamp: float = None

class PredictionRequest(BaseModel):
    user_id: str
    late_screen_mins: float
    night_unlocks: int
    daily_steps: float
    bedtime_timestamp: float = None

# ==========================================
# REST API ENDPOINTS
# ==========================================
@app.get("/")
def root():
    return {
        "status": "online",
        "system": "Sleep Quality Telemetry & Recommendation Engine",
        "model_loaded": model is not None
    }

@app.post("/api/log-caffeine")
def log_caffeine(data: CaffeineRequest):
    """Logs caffeine consumption timestamp and dosage into SQLite."""
    ts = data.timestamp if data.timestamp else time.time()
    
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO caffeine_logs (user_id, dose_mg, timestamp) VALUES (?, ?, ?)",
        (data.user_id, data.dose_mg, ts)
    )
    conn.commit()
    conn.close()

    return {
        "status": "success",
        "message": f"Logged {data.dose_mg} mg caffeine",
        "logged_at": datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S')
    }

@app.post("/api/predict-sleep")
def predict_sleep(data: PredictionRequest):
    """Ingests telemetry features, calculates caffeine decay, predicts score, and outputs recommendations."""
    if model is None:
        raise HTTPException(status_code=500, detail="ML Model file not loaded. Ensure 'sleep_predictor_rf.pkl' exists in directory.")

    bedtime_ts = data.bedtime_timestamp if data.bedtime_timestamp else time.time()
    
    # 1. Compute biological active caffeine at bedtime
    active_caffeine = calculate_active_caffeine(data.user_id, bedtime_ts)

    # 2. Construct feature dataframe matching ML model schema
    input_df = pd.DataFrame([{
        'late_screen_mins': data.late_screen_mins,
        'night_unlocks': data.night_unlocks,
        'daily_steps': data.daily_steps,
        'active_caffeine_bedtime_mg': active_caffeine
    }])

    # 3. Predict Sleep Score (bounded to 1.0 - 10.0 scale)
    predicted_score = float(model.predict(input_df)[0])
    predicted_score = round(max(1.0, min(10.0, predicted_score)), 2)

    # 4. Generate targeted suggestions
    recommendations = generate_sleep_recommendations(
        data.late_screen_mins,
        data.night_unlocks,
        data.daily_steps,
        active_caffeine,
        predicted_score
    )

    # 5. Persist record to database
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO daily_predictions 
        (user_id, date, late_screen_mins, night_unlocks, daily_steps, active_caffeine_mg, predicted_score)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        data.user_id,
        datetime.now().strftime('%Y-%m-%d'),
        data.late_screen_mins,
        data.night_unlocks,
        data.daily_steps,
        active_caffeine,
        predicted_score
    ))
    conn.commit()
    conn.close()

    return {
        "user_id": data.user_id,
        "predicted_sleep_quality": predicted_score,
        "telemetry_summary": {
            "late_screen_mins": data.late_screen_mins,
            "night_unlocks": data.night_unlocks,
            "daily_steps": data.daily_steps,
            "active_caffeine_at_bedtime_mg": active_caffeine
        },
        "recommendations": recommendations
    }