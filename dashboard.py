"""
Streamlit dashboard for Telemetry-Based Sleep Predictor.
Supports live prediction (with caffeine dose), sample replay, feedback submission, and trend viewing.
"""
import os
import time
import requests
import streamlit as st
import plotly.graph_objects as go

API_BASE = os.getenv("SLEEP_API_URL", "http://127.0.0.1:8000")
API_KEY = os.getenv("SLEEP_API_KEY", "dev-key-change-me")
HEADERS = {"X-API-Key": API_KEY, "Content-Type": "application/json"}

st.set_page_config(page_title="Sleep Telemetry Dashboard", layout="wide")

st.title("🌙 Multimodal Telemetry Sleep Predictor")
st.caption("Real-Time Telemetry & Pharmacokinetic Sleep Quality Analytics")

# Sidebar - Live Prediction Inputs
st.sidebar.header("📊 Input Telemetry Controls")
user_id = st.sidebar.text_input("User ID", "demo_user", key="sidebar_user_id")
late_screen = st.sidebar.slider("Late Screen Usage (mins)", 0.0, 240.0, 45.0, key="sb_screen")
unlocks = st.sidebar.slider("Night Unlocks", 0, 20, 4, key="sb_unlocks")
steps = st.sidebar.number_input(
    "Daily Steps",
    min_value=0,
    max_value=30000,
    value=850,
    step=100,
    format="%d",
    key="sb_steps",
)
caffeine_dose = st.sidebar.number_input(
    "Caffeine Dose (mg)",
    min_value=0.0,
    max_value=600.0,
    value=0.0,
    step=10.0,
    key="sb_caffeine_dose",
)
caffeine_hours_ago = st.sidebar.number_input(
    "Caffeine Taken (hours before bed)",
    min_value=0.0,
    max_value=24.0,
    value=4.0,
    step=0.5,
    key="sb_caffeine_hrs",
)
should_log_caffeine = st.sidebar.checkbox(
    "Record new caffeine intake to 24h log",
    value=True,
    key="sb_log_caffeine",
)

if st.sidebar.button("Predict Sleep Score", key="btn_predict"):
    payload = {
        "user_id": user_id,
        "late_screen_mins": late_screen,
        "night_unlocks": unlocks,
        "daily_steps": steps,
        "caffeine_dose_mg": caffeine_dose,
        "caffeine_hours_ago": caffeine_hours_ago,
        "log_caffeine": should_log_caffeine,
    }
    try:
        res = requests.post(f"{API_BASE}/api/predict-sleep", json=payload, headers=HEADERS, timeout=10)
    except Exception as exc:
        st.error(f"Could not reach API at {API_BASE}: {exc}")
        res = None

    if res is not None and res.status_code == 200:
        data = res.json()
        score = data["predicted_sleep_quality"]
        st.session_state["last_prediction_id"] = data.get("prediction_id")

        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric(label="Predicted Sleep Score", value=f"{score} / 10.0")
            active_caf = data.get("telemetry_summary", {}).get("active_caffeine_at_bedtime_mg", 0.0)
            st.caption(f"Estimated active caffeine at bedtime: **{active_caf} mg**")
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=score,
                    domain={"x": [0, 1], "y": [0, 1]},
                    gauge={"axis": {"range": [1, 10]}, "bar": {"color": "#6366f1"}},
                )
            )
            st.plotly_chart(fig, width="stretch")

        with col2:
            st.subheader("💡 Prescriptive Recommendations")
            for tip in data.get("recommendations", []):
                st.info(tip)

            if data.get("improvement_potential"):
                st.subheader("🚀 What-If Counterfactual Gains")
                for item in data["improvement_potential"]:
                    st.success(f"{item['action']} -> +{item['expected_gain']} pts")
    elif res is not None:
        st.error(f"Prediction failed ({res.status_code}): {res.text}")

st.sidebar.divider()
st.sidebar.subheader("▶️ Sample Night Replay")
if st.sidebar.button("Run 2-Night Replay", key="btn_replay"):
    sample_nights = [
        {
            "user_id": user_id,
            "late_screen_mins": 90.0,
            "night_unlocks": 12,
            "daily_steps": 3500.0,
            "caffeine_dose_mg": 120.0,
            "caffeine_hours_ago": 3.0,
            "log_caffeine": True,
        },
        {
            "user_id": user_id,
            "late_screen_mins": 20.0,
            "night_unlocks": 2,
            "daily_steps": 10500.0,
            "caffeine_dose_mg": 0.0,
            "caffeine_hours_ago": 0.0,
            "log_caffeine": False,
        },
    ]
    for idx, night in enumerate(sample_nights, 1):
        r = requests.post(f"{API_BASE}/api/predict-sleep", json=night, headers=HEADERS, timeout=10)
        if r.status_code == 200:
            out = r.json()
            st.sidebar.write(f"Night {idx}: **{out['predicted_sleep_quality']} / 10**")
        else:
            st.sidebar.error(f"Night {idx} error: {r.status_code}")
        time.sleep(0.5)

st.divider()
st.header("📝 Record Ground Truth Feedback Data")

with st.form("daily_entry_form"):
    col1, col2 = st.columns(2)
    with col1:
        f_user = st.text_input("User ID", "friend_1", key="feedback_user_id")
        f_date = st.date_input("Date", key="fb_date")
        f_screen = st.number_input("Late Screen Time (mins)", 0.0, 240.0, 30.0, key="fb_screen")
        f_unlocks = st.number_input("Night Unlocks", 0, 20, 2, key="fb_unlocks")
        f_steps = st.number_input("Daily Steps", 0, 30000, 8000, step=100, key="fb_steps")

    with col2:
        f_caffeine = st.number_input("Caffeine Dose (mg)", 0.0, 600.0, 0.0, step=10.0, key="fb_caffeine")
        f_caffeine_hrs = st.number_input("Caffeine Taken (hours before bed)", 0.0, 24.0, 4.0, step=0.5, key="fb_caffeine_hrs")
        f_actual_score = st.slider("Next Morning Actual Sleep Rating (1-10)", 1.0, 10.0, 7.5, step=0.5, key="fb_score")

    submit_btn = st.form_submit_button("Submit & Save to DB")

if submit_btn:
    payload_pred = {
        "user_id": f_user,
        "late_screen_mins": f_screen,
        "night_unlocks": f_unlocks,
        "daily_steps": f_steps,
        "caffeine_dose_mg": f_caffeine,
        "caffeine_hours_ago": f_caffeine_hrs,
        "log_caffeine": True,
    }
    res = requests.post(f"{API_BASE}/api/predict-sleep", json=payload_pred, headers=HEADERS, timeout=10)
    if res.status_code == 200:
        pred_id = res.json().get("prediction_id")
        payload_fb = {
            "user_id": f_user,
            "prediction_id": pred_id,
            "actual_score": f_actual_score,
            "date": str(f_date),
        }
        fb_res = requests.post(f"{API_BASE}/api/feedback", json=payload_fb, headers=HEADERS, timeout=10)
        if fb_res.status_code == 200:
            st.success(f"Saved feedback (#{pred_id}) for {f_user} -> Rating: {f_actual_score}")
        else:
            st.error(f"Feedback error ({fb_res.status_code}): {fb_res.text}")
    else:
        st.error(f"Prediction error ({res.status_code}): {res.text}")

st.divider()
st.header("📈 User Sleep Trends")
trend_user = st.text_input("Trend User ID", user_id, key="trend_user_id")
if st.button("Load Trends", key="btn_trends"):
    t_res = requests.get(f"{API_BASE}/api/trends/{trend_user}", headers=HEADERS, timeout=10)
    if t_res.status_code == 200:
        t_data = t_res.json()
        m1, m2, m3 = st.columns(3)
        m1.metric("This Week Avg", t_data.get("this_week_avg") or "N/A")
        m2.metric("Last Week Avg", t_data.get("last_week_avg") or "N/A")
        m3.metric("Good Sleep Streak (days)", t_data.get("good_sleep_streak_days", 0))
        st.json(t_data.get("series", []))
    else:
        st.info("No trend records found yet for this user.")