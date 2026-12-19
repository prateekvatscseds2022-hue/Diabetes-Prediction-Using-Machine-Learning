import joblib
import os

# Load trained models
models = joblib.load("models/all_models.pkl")

# Select model after reviewing evaluation results
best_model_name = "Logistic Regression"

best_model = models[best_model_name]

# Create model directory
os.makedirs("models", exist_ok=True)

# Save selected model
joblib.dump(
    best_model,
    "models/diabetes_model.pkl"
)

print("Selected model:", best_model_name)
print("Model saved successfully!")