import os
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from models.hybrid_explainer import generate_shap_lime_hybrid

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
feature_columns = ["Open", "High", "Low", "Close", "Volume"]

model = tf.keras.models.load_model(os.path.join(BASE_DIR, "models", "lstm_autoencoder.h5"), compile=False)
scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler_lstm.pkl"))
df = pd.read_csv(os.path.join(BASE_DIR, "data", "sample_with_anomalies.csv"))

X = df[feature_columns].values
sample_explanations = []

for i in range(min(5, len(df))):
    x = df.iloc[i][feature_columns]
    explanation = generate_shap_lime_hybrid(
        model=model,
        scaler=scaler,
        input_vector=x,
        feature_names=feature_columns,
        expected_timesteps=10
    )
    sample_explanations.append(explanation)

metrics = []
for explanation in sample_explanations:
    shap_vals = np.array([explanation[f]["shap"] for f in feature_columns])
    lime_vals = np.array([explanation[f]["lime"] for f in feature_columns])
    combined = np.array([explanation[f]["combined"] for f in feature_columns])

    fidelity = np.corrcoef(shap_vals, lime_vals)[0, 1] if np.std(shap_vals) and np.std(lime_vals) else 0.0
    sparsity = np.sum(np.abs(combined) < 1e-3) / len(combined)
    consistency = np.mean(np.abs(shap_vals - lime_vals))

    metrics.append({
        "fidelity": fidelity,
        "sparsity": sparsity,
        "consistency": consistency
    })

df_metrics = pd.DataFrame(metrics)
df_metrics.to_csv(os.path.join(BASE_DIR, "data", "explanation_metrics.csv"), index=False)
print(df_metrics)

#  Export the explanation evaluation metrics to CSV
output_path = os.path.join(BASE_DIR, "data", "explanation_metrics.csv")
df_metrics.to_csv(output_path, index=False)
print(f"✅ Explanation metrics exported to {output_path}")

