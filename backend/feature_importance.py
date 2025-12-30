import pickle
import pandas as pd

model = pickle.load(open("model.pkl", "rb"))

features = [
    "streaming_hours",
    "skip_rate",
    "subscription_type",
    "inactivity_days"
]

importance = model.feature_importances_

df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

print(df)
