import streamlit as st
import pandas as pd
import requests

st.title("🎧 Spotify Churn Prediction – CSV Based")

# CSV path
CSV_PATH = "../data/spotify_churn.csv"

# --- Encoding maps ---
sub_map = {"Free": 0, "Premium": 1}
country_map = {
    "India": 0, "USA": 1, "UK": 2, "Germany": 3,
    "Canada": 4, "Australia": 5, "Brazil": 6, "France": 7,
    "Mexico": 8
}

# --- Read CSV ---
try:
    df = pd.read_csv(CSV_PATH)
    st.subheader("📄 Input CSV Data")
    st.dataframe(df)
except Exception as e:
    st.error(f"CSV file read error: {e}")
    st.stop()

# --- Predict button ---
if st.button("🔮 Predict Churn from CSV"):
    preds = []
    probs = []

    for _, row in df.iterrows():
        # When creating payload for API
        payload = {
    "subscription_type": sub_map.get(row["subscription_type"], 0),
    "age": int(row["age"]),
    "country": country_map.get(row["country"], 0),
    "avg_listening_hours_per_week": float(row["avg_listening_hours_per_week"]),
    "login_frequency_per_week": int(row["login_frequency_per_week"]),
    "songs_skipped_per_week": int(row["songs_skipped_per_week"]),
    "playlists_created": int(row["playlists_created"]),
    "days_since_last_login": int(row["days_since_last_login"]),
    "monthly_spend_usd": float(row["monthly_spend_usd"])
        }


        try:
            res = requests.post("http://127.0.0.1:5000/predict", json=payload)
            out = res.json()

            if "churn_prediction" not in out:
                st.error(f"API Error: {out}")
                st.stop()

            preds.append(out["churn_prediction"])
            probs.append(out["churn_probability"])

        except Exception as e:
            st.error(f"API request failed: {e}")
            st.stop()

    # Add prediction columns
    df["predicted_churn"] = preds
    df["churn_probability"] = probs

    st.success("✅ Churn Prediction Completed")
    st.subheader("📊 Prediction Output")
    st.dataframe(df)
