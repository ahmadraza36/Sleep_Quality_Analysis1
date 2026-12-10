"""
FastAPI backend for Telemetry-Based Sleep Predictor.
Supports caffeine pharmacokinetics, feedback personalization, counterfactuals, and trends.
"""
import json
import math
import pickle
import secrets
import sqlite3
import time
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from config import (
    ABSORPTION_RATE_PER_HOUR,
    API_KEY,
    BOUNDS,
    CAFFEINE_HALF_LIFE_HOURS,
    DB_NAME,
    FEATURES,
    GOOD_SLEEP_THRESHOLD,
    HALF_LIFE_RANGE,
    MAX_SINGLE_DOSE_MG,
    META_PATH,
    MIN_FEEDBACK_FOR_PERSONALIZATION,
    MODEL_PATH,
    SHRINKAGE_K,
)


@contextmanager
def get_db():
    conn = sqlite3.connect(DB_NAME, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_conn():
    conn = sqlite3.connect(DB_NAME, timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    with get_db() as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS caffeine_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                dose_mg REAL,
                timestamp REAL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS daily_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                date TEXT,
                late_screen_mins REAL,
                night_unlocks INTEGER,
                daily_steps REAL,
                active_caffeine_mg REAL,
                motion_variance REAL,
                ambient_lux REAL,
                predicted_score REAL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id TEXT PRIMARY KEY,
                half_life_hours REAL NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                prediction_id INTEGER NOT NULL UNIQUE,
                actual_score REAL NOT NULL,
                created_ts REAL NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_caf_user_ts ON caffeine_logs(user_id, timestamp)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_pred_user_date ON daily_predictions(user_id, date)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_fb_user ON feedback(user_id)")


def load_artifacts(app: FastAPI):
    with open(MODEL_PATH, "rb") as f:
        app.state.model = pickle.load(f)
    try:
        with open(META_PATH, "r", encoding="utf-8") as f:
            app.state.meta = json.load(f)
    except FileNotFoundError:
        app.state.meta = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    app.state.model = None
    app.state.meta = {}
    try:
        load_artifacts(app)
        print(f"Model loaded from '{MODEL_PATH}'")
    except Exception as exc:
        print(f"Warning: could not load '{MODEL_PATH}': {exc}")
    if API_KEY == "dev-key-change-me":
        print("Warning: using default dev API key. Set SLEEP_API_KEY env var in production.")
    yield


app = FastAPI(
    title="Telemetry-Based Sleep Predictor API",
    description="Multimodal telemetry sleep quality predictor with personalization, feedback loop, and trends.",
    version="4.2.0",
    lifespan=lifespan,
)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: Optional[str] = Security(api_key_header)):
    if key is None or not secrets.compare_digest(key.encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


protected = APIRouter(dependencies=[Depends(require_api_key)])


class CaffeineRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    dose_mg: float = Field(gt=0, le=MAX_SINGLE_DOSE_MG)
    timestamp: Optional[float] = None


class ProfileRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    half_life_hours: float = Field(ge=HALF_LIFE_RANGE[0], le=HALF_LIFE_RANGE[1])


class PredictionRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    late_screen_mins: float = Field(ge=BOUNDS["late_screen_mins"][0], le=BOUNDS["late_screen_mins"][1])
    night_unlocks: int = Field(ge=BOUNDS["night_unlocks"][0], le=BOUNDS["night_unlocks"][1])
    daily_steps: float = Field(ge=BOUNDS["daily_steps"][0], le=BOUNDS["daily_steps"][1])
    caffeine_dose_mg: Optional[float] = Field(default=None, ge=0.0, le=MAX_SINGLE_DOSE_MG)
    caffeine_hours_ago: float = Field(default=4.0, ge=0.0, le=24.0)
    log_caffeine: bool = True
    motion_variance: float = Field(default=0.25, ge=BOUNDS["motion_variance"][0], le=BOUNDS["motion_variance"][1])
    ambient_lux: float = Field(default=10.0, ge=BOUNDS["ambient_lux"][0], le=BOUNDS["ambient_lux"][1])
    bedtime_timestamp: Optional[float] = None

class FeedbackRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    actual_score: float = Field(ge=1.0, le=10.0)
    date: Optional[str] = None
    prediction_id: Optional[int] = None


def caffeine_in_body(
    dose_mg: float,
    hours: float,
    half_life: float,
    ka: float = ABSORPTION_RATE_PER_HOUR,
) -> float:
    if hours <= 0:
        return 0.0
    ke = math.log(2) / half_life
    if abs(ka - ke) < 1e-9:
        return dose_mg * ka * hours * math.exp(-ke * hours)
    return dose_mg * ka / (ka - ke) * (math.exp(-ke * hours) - math.exp(-ka * hours))


def get_half_life(conn: sqlite3.Connection, user_id: str) -> float:
    row = conn.execute("SELECT half_life_hours FROM user_profiles WHERE user_id = ?", (user_id,)).fetchone()
    return float(row["half_life_hours"]) if row else CAFFEINE_HALF_LIFE_HOURS


def calculate_active_caffeine(
    conn: sqlite3.Connection,
    user_id: str,
    bedtime_ts: float,
    half_life: Optional[float] = None,
) -> float:
    half_life = half_life or get_half_life(conn, user_id)
    logs = conn.execute(
        "SELECT dose_mg, timestamp FROM caffeine_logs WHERE user_id = ? AND timestamp >= ? AND timestamp <= ?",
        (user_id, bedtime_ts - 24 * 3600, bedtime_ts),
    ).fetchall()
    total = sum(
        caffeine_in_body(r["dose_mg"], (bedtime_ts - r["timestamp"]) / 3600.0, half_life)
        for r in logs
    )
    return round(min(total, BOUNDS["active_caffeine_bedtime_mg"][1]), 2)


def get_personalization(conn: sqlite3.Connection, user_id: str) -> dict:
    rows = conn.execute(
        """
        SELECT f.actual_score AS actual, p.predicted_score AS pred
        FROM feedback f
        JOIN daily_predictions p ON p.id = f.prediction_id
        WHERE f.user_id = ?
        ORDER BY f.id DESC
        LIMIT 30
        """,
        (user_id,),
    ).fetchall()
    n = len(rows)
    errors = [r["actual"] - r["pred"] for r in rows]
    raw_bias = sum(errors) / n if n else 0.0
    mae = sum(abs(e) for e in errors) / n if n else None
    active = n >= MIN_FEEDBACK_FOR_PERSONALIZATION
    bias = raw_bias * n / (n + SHRINKAGE_K) if active else 0.0
    return {
        "active": active,
        "feedback_count": n,
        "needed_for_activation": MIN_FEEDBACK_FOR_PERSONALIZATION,
        "bias_applied": round(bias, 3),
        "raw_mean_error": round(raw_bias, 3) if n else None,
        "model_mae_on_user": round(mae, 3) if mae is not None else None,
    }


LEVERS = {
    "late_screen_mins": (lambda v: max(0.0, v - 30.0), "Cut late-night screen time by 30 mins"),
    "night_unlocks": (lambda v: min(v, 2), "Keep overnight phone unlocks to 2 or fewer"),
    "active_caffeine_bedtime_mg": (lambda v: v * 0.5, "Halve afternoon/evening caffeine"),
    "daily_steps": (lambda v: max(v, 8000.0), "Reach 8,000 steps during the day"),
}


def improvement_potential(
    model,
    row: dict,
    feature_order: list,
    base_pred: float,
    top_n: int = 3,
) -> list:
    variants, labels = [], []
    for feat, (fn, label) in LEVERS.items():
        new_val = fn(row[feat])
        if abs(new_val - row[feat]) < 1e-9:
            continue
        variant = dict(row)
        variant[feat] = new_val
        variants.append(variant)
        labels.append(label)
    if not variants:
        return []
    preds = model.predict(pd.DataFrame(variants)[feature_order])
    out = [
        {"action": lab, "expected_gain": round(float(p) - base_pred, 2)}
        for lab, p in zip(labels, preds)
        if float(p) - base_pred >= 0.05
    ]
    out.sort(key=lambda d: d["expected_gain"], reverse=True)
    return out[:top_n]


def generate_sleep_recommendations(
    late_screen_mins,
    night_unlocks,
    daily_steps,
    active_caffeine,
    score,
    max_tips: int = 3,
) -> list[str]:
    tips: list[tuple[float, str]] = []
    if active_caffeine > 50:
        tips.append((active_caffeine / 50.0, f"High lingering caffeine ({active_caffeine} mg). Avoid caffeine past 2:00 PM."))
    elif active_caffeine > 20:
        tips.append((0.6, f"Moderate caffeine remaining ({active_caffeine} mg). Prefer herbal tea in the evening."))
    if late_screen_mins > 60:
        tips.append((late_screen_mins / 60.0, f"High late-night screen time ({int(late_screen_mins)} mins). Limit usage past 9 PM."))
    if daily_steps < 5000:
        tips.append((5000.0 / max(daily_steps, 1000.0), f"Low daily movement ({int(daily_steps)} steps). Light daytime walking helps."))
    if night_unlocks > 5:
        tips.append((night_unlocks / 5.0, f"Frequent overnight unlocks ({night_unlocks}). Enable Do Not Disturb."))
    if late_screen_mins > 90 and night_unlocks > 5:
        tips.append((1.8, "Delayed sleep onset pattern detected from late screen use and frequent night unlocks."))

    tips.sort(key=lambda t: t[0], reverse=True)
    messages = [m for _, m in tips[:max_tips]]
    if not messages or score >= 8.5:
        messages.append("Strong sleep habits today! Keep this routine for steady recovery.")
    return messages


def _parse_date(s: str):
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        raise HTTPException(status_code=422, detail="date must be in YYYY-MM-DD format")


@app.get("/")
def root(request: Request):
    meta = request.app.state.meta
    return {
        "status": "online",
        "system": "Telemetry-Based Sleep Predictor API",
        "features_supported": len(FEATURES),
        "model_loaded": request.app.state.model is not None,
        "model_version": meta.get("version"),
        "trained_on": meta.get("data"),
    }


@protected.post("/api/admin/reload-model")
def reload_model(request: Request):
    try:
        load_artifacts(request.app)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reload failed: {exc}")
    return {"status": "reloaded", "model_version": request.app.state.meta.get("version")}


@protected.post("/api/profile")
def set_profile(data: ProfileRequest, conn: sqlite3.Connection = Depends(get_conn)):
    conn.execute(
        """
        INSERT INTO user_profiles (user_id, half_life_hours)
        VALUES (?, ?)
        ON CONFLICT(user_id) DO UPDATE SET half_life_hours = excluded.half_life_hours
        """,
        (data.user_id, data.half_life_hours),
    )
    conn.commit()
    return {"status": "success", "user_id": data.user_id, "half_life_hours": data.half_life_hours}


@protected.post("/api/log-caffeine")
def log_caffeine(data: CaffeineRequest, conn: sqlite3.Connection = Depends(get_conn)):
    ts = data.timestamp if data.timestamp is not None else time.time()
    conn.execute(
        "INSERT INTO caffeine_logs (user_id, dose_mg, timestamp) VALUES (?, ?, ?)",
        (data.user_id, data.dose_mg, ts),
    )
    conn.commit()
    return {
        "status": "success",
        "message": f"Logged {data.dose_mg} mg caffeine",
        "logged_at": datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S"),
    }


@protected.post("/api/predict-sleep")
def predict_sleep(
    data: PredictionRequest,
    request: Request,
    conn: sqlite3.Connection = Depends(get_conn),
):
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run 'python train_model.py' first.")

    bedtime_ts = data.bedtime_timestamp if data.bedtime_timestamp is not None else time.time()

    if data.log_caffeine and data.caffeine_dose_mg is not None and data.caffeine_dose_mg > 0:
        caf_ts = bedtime_ts - (data.caffeine_hours_ago * 3600.0)
        conn.execute(
            "INSERT INTO caffeine_logs (user_id, dose_mg, timestamp) VALUES (?, ?, ?)",
            (data.user_id, data.caffeine_dose_mg, caf_ts),
        )
        conn.commit()

    half_life = get_half_life(conn, data.user_id)
    active_caffeine = calculate_active_caffeine(conn, data.user_id, bedtime_ts, half_life)

    feature_order = request.app.state.meta.get("features", FEATURES)
    row = {
        "late_screen_mins": data.late_screen_mins,
        "night_unlocks": data.night_unlocks,
        "daily_steps": data.daily_steps,
        "active_caffeine_bedtime_mg": active_caffeine,
        "motion_variance": data.motion_variance,
        "ambient_lux": data.ambient_lux,
    }
    base_score = round(max(1.0, min(10.0, float(model.predict(pd.DataFrame([row])[feature_order])[0]))), 2)

    pers = get_personalization(conn, data.user_id)
    final_score = round(max(1.0, min(10.0, base_score + pers["bias_applied"])), 2)

    what_if = improvement_potential(model, row, feature_order, base_score)
    recommendations = generate_sleep_recommendations(
        data.late_screen_mins,
        data.night_unlocks,
        data.daily_steps,
        active_caffeine,
        final_score,
    )

    pred_date = datetime.fromtimestamp(bedtime_ts).strftime("%Y-%m-%d")
    cur = conn.execute(
        """
        INSERT INTO daily_predictions (
            user_id, date, late_screen_mins, night_unlocks, daily_steps,
            active_caffeine_mg, motion_variance, ambient_lux, predicted_score
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            data.user_id,
            pred_date,
            data.late_screen_mins,
            data.night_unlocks,
            data.daily_steps,
            active_caffeine,
            data.motion_variance,
            data.ambient_lux,
            base_score,
        ),
    )
    conn.commit()

    return {
        "prediction_id": cur.lastrowid,
        "user_id": data.user_id,
        "date": pred_date,
        "predicted_sleep_quality": final_score,
        "base_model_score": base_score,
        "personalization": pers,
        "telemetry_summary": {
            "late_screen_mins": data.late_screen_mins,
            "night_unlocks": data.night_unlocks,
            "daily_steps": data.daily_steps,
            "active_caffeine_at_bedtime_mg": active_caffeine,
            "caffeine_half_life_hours": half_life,
        },
        "recommendations": recommendations,
        "improvement_potential": what_if,
    }

@protected.post("/api/feedback")
def submit_feedback(data: FeedbackRequest, conn: sqlite3.Connection = Depends(get_conn)):
    if data.prediction_id is not None:
        pred = conn.execute(
            "SELECT id, predicted_score, date FROM daily_predictions WHERE id = ? AND user_id = ?",
            (data.prediction_id, data.user_id),
        ).fetchone()
    elif data.date:
        d = _parse_date(data.date).isoformat()
        pred = conn.execute(
            """
            SELECT id, predicted_score, date
            FROM daily_predictions
            WHERE user_id = ? AND date = ?
            ORDER BY id DESC LIMIT 1
            """,
            (data.user_id, d),
        ).fetchone()
    else:
        pred = conn.execute(
            """
            SELECT id, predicted_score, date
            FROM daily_predictions
            WHERE user_id = ?
            ORDER BY id DESC LIMIT 1
            """,
            (data.user_id,),
        ).fetchone()

    if pred is None:
        raise HTTPException(status_code=404, detail="No matching prediction found for this user.")

    conn.execute(
        """
        INSERT INTO feedback (user_id, prediction_id, actual_score, created_ts)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(prediction_id) DO UPDATE SET
            actual_score = excluded.actual_score,
            created_ts = excluded.created_ts
        """,
        (data.user_id, pred["id"], data.actual_score, time.time()),
    )
    conn.commit()

    return {
        "status": "success",
        "prediction_id": pred["id"],
        "date": pred["date"],
        "predicted_score": pred["predicted_score"],
        "actual_score": data.actual_score,
        "error": round(data.actual_score - pred["predicted_score"], 2),
        "personalization": get_personalization(conn, data.user_id),
    }


@protected.get("/api/personalization/{user_id}")
def personalization_status(user_id: str, conn: sqlite3.Connection = Depends(get_conn)):
    return {**get_personalization(conn, user_id), "caffeine_half_life_hours": get_half_life(conn, user_id)}


@protected.get("/api/history/{user_id}")
def get_history(user_id: str, limit: int = Query(14, ge=1, le=90), conn: sqlite3.Connection = Depends(get_conn)):
    rows = conn.execute(
        "SELECT * FROM daily_predictions WHERE user_id = ? ORDER BY id DESC LIMIT ?",
        (user_id, limit),
    ).fetchall()
    if not rows:
        raise HTTPException(status_code=404, detail="No predictions found for this user.")
    history = [dict(r) for r in rows]
    scores = [r["predicted_score"] for r in history]
    trend = round(scores[0] - sum(scores[1:]) / len(scores[1:]), 2) if len(scores) >= 2 else None
    return {
        "user_id": user_id,
        "count": len(history),
        "average_score": round(sum(scores) / len(scores), 2),
        "latest_vs_previous_avg": trend,
        "history": history,
    }


@protected.get("/api/trends/{user_id}")
def get_trends(user_id: str, days: int = Query(30, ge=7, le=180), conn: sqlite3.Connection = Depends(get_conn)):
    rows = conn.execute(
        """
        SELECT p.date, p.predicted_score, p.late_screen_mins, p.night_unlocks, p.daily_steps,
               p.active_caffeine_mg, p.motion_variance, p.ambient_lux, f.actual_score
        FROM daily_predictions p
        LEFT JOIN feedback f ON f.prediction_id = p.id
        WHERE p.user_id = ?
          AND p.id IN (SELECT MAX(id) FROM daily_predictions WHERE user_id = ? GROUP BY date)
        ORDER BY p.date DESC LIMIT ?
        """,
        (user_id, user_id, days),
    ).fetchall()
    if not rows:
        raise HTTPException(status_code=404, detail="No predictions found for this user.")

    series = [dict(r) for r in rows][::-1]
    dates = [_parse_date(s["date"]) for s in series]
    latest = dates[-1]

    def in_window(lo_days, hi_days):
        return [
            s for s, d in zip(series, dates)
            if latest - timedelta(days=hi_days) < d <= latest - timedelta(days=lo_days)
        ]

    this_week, prev_week = in_window(0, 7), in_window(7, 14)

    def avg(items, key):
        vals = [i[key] for i in items if i[key] is not None]
        return round(sum(vals) / len(vals), 2) if vals else None

    this_avg, prev_avg = avg(this_week, "predicted_score"), avg(prev_week, "predicted_score")

    feature_changes = {}
    if prev_week:
        for k in [
            "late_screen_mins",
            "night_unlocks",
            "daily_steps",
            "active_caffeine_mg",
            "motion_variance",
            "ambient_lux",
        ]:
            a, b = avg(this_week, k), avg(prev_week, k)
            if a is not None and b is not None:
                feature_changes[k] = {"this_week": a, "last_week": b, "change": round(a - b, 2)}

    streak, expected, i = 0, latest, len(series) - 1
    while i >= 0 and dates[i] == expected and series[i]["predicted_score"] >= GOOD_SLEEP_THRESHOLD:
        streak += 1
        expected -= timedelta(days=1)
        i -= 1

    best = max(series, key=lambda s: s["predicted_score"])
    worst = min(series, key=lambda s: s["predicted_score"])
    return {
        "user_id": user_id,
        "days_covered": len(series),
        "this_week_avg": this_avg,
        "last_week_avg": prev_avg,
        "change_vs_last_week": round(this_avg - prev_avg, 2) if this_avg is not None and prev_avg is not None else None,
        "good_sleep_streak_days": streak,
        "good_sleep_threshold": GOOD_SLEEP_THRESHOLD,
        "best_day": {"date": best["date"], "score": best["predicted_score"]},
        "worst_day": {"date": worst["date"], "score": worst["predicted_score"]},
        "feature_changes": feature_changes,
        "series": [{"date": s["date"], "predicted": s["predicted_score"], "actual": s["actual_score"]} for s in series],
    }


app.include_router(protected)