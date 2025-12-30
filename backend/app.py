import pandas as pd
from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)
model = joblib.load("model.pkl")  # trained model

MODEL_COLUMNS = [
    "subscription_type",
    "age",
    "country",
    "avg_listening_hours_per_week",
    "login_frequency_per_week",
    "songs_skipped_per_week",
    "playlists_created",
    "days_since_last_login",
    "monthly_spend_usd"
]

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    try:
        # Map JSON to DataFrame using exact feature names
        X = pd.DataFrame([{
            "subscription_type": data["subscription_type"],
            "age": data["age"],
            "country": data["country"],
            "avg_listening_hours_per_week": data["avg_listening_hours_per_week"],
            "login_frequency_per_week": data["login_frequency_per_week"],
            "songs_skipped_per_week": data["songs_skipped_per_week"],
            "playlists_created": data["playlists_created"],
            "days_since_last_login": data["days_since_last_login"],
            "monthly_spend_usd": data["monthly_spend_usd"]
        }], columns=MODEL_COLUMNS)

        prob = model.predict_proba(X)[0][1]
        pred = int(prob >= 0.5)

        return jsonify({
            "churn_prediction": pred,
            "churn_probability": round(float(prob), 4)
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)
