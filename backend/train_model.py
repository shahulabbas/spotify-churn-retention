# train_model.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, roc_auc_score
import joblib

# Step 1: Load CSV
df = pd.read_csv("../data/spotify_churn.csv")

# Step 2: Encode categorical variables
le_sub = LabelEncoder()
df["subscription_type"] = le_sub.fit_transform(df["subscription_type"])

le_country = LabelEncoder()
df["country"] = le_country.fit_transform(df["country"])

# Step 3: Features and target
# We use the original CSV feature names
X = df[[
    "subscription_type",
    "age",
    "country",
    "avg_listening_hours_per_week",
    "login_frequency_per_week",
    "songs_skipped_per_week",
    "playlists_created",
    "days_since_last_login",
    "monthly_spend_usd"
]]
y = df["churn"]

# Step 4: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Train RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Step 6: Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
roc = roc_auc_score(y_test, model.predict_proba(X_test)[:,1])
print(f"Accuracy: {acc*100:.2f}% | ROC-AUC: {roc:.4f}")

# Step 7: Save model
joblib.dump(model, "./model.pkl")
print("Trained model saved as backend/model.pkl")
