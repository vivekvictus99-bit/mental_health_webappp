import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
import os

# Sample dataset (replace with your CSV later)
data = {
    'sleep': [4, 6, 8, 5, 7, 3, 9, 6],
    'work_stress': [8, 5, 2, 7, 3, 9, 1, 6],
    'social_support': [2, 6, 8, 3, 7, 1, 9, 5],
    'family_history': [1, 0, 0, 1, 0, 1, 0, 1],
    'target': [2, 1, 0, 2, 0, 2, 0, 1]
}

df = pd.DataFrame(data)

X = df.drop("target", axis=1)
y = df["target"]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Create model folder if not exists
os.makedirs("model", exist_ok=True)

# Save model
joblib.dump(model, "model/mental_health_model.pkl")

print("✅ Model saved successfully!")
