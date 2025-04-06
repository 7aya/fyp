import csv

import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from sklearn.metrics import precision_score, recall_score, f1_score
import os
import sys
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from models.hybrid_explainer import generate_shap_lime_hybrid


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

dense_model = tf.keras.models.load_model(os.path.join(BASE_DIR, "models", "autoencoder.h5"), compile=False)
dense_scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))

lstm_model = tf.keras.models.load_model(os.path.join(BASE_DIR, "models", "lstm_autoencoder.h5"), compile=False)
lstm_scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler_lstm.pkl"))

df_clean = pd.read_csv(os.path.join(BASE_DIR, "data", "sample_clean_data.csv"))
df_anomalous = pd.read_csv(os.path.join(BASE_DIR, "data", "sample_with_anomalies.csv"))

FEATURE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def compute_ensemble_anomaly_score(input_data, scaler_dense, model_dense, scaler_lstm, model_lstm, timesteps=10):
    scaled_dense = scaler_dense.transform(input_data)
    mse_dense = np.mean(np.square(model_dense.predict(scaled_dense, verbose=0) - scaled_dense), axis=1)
    batch_size, n_features = input_data.shape
    seq_lstm = np.tile(input_data, (1, timesteps)).reshape(batch_size, timesteps, n_features)
    flat_seq = seq_lstm.reshape(-1, n_features)
    scaled_lstm_flat = scaler_lstm.transform(flat_seq)
    scaled_lstm = scaled_lstm_flat.reshape(batch_size, timesteps, n_features)
    mse_lstm = np.mean(np.square(model_lstm.predict(scaled_lstm, verbose=0) - scaled_lstm), axis=(1, 2))
    ensemble_score = 0.5 * mse_dense + 0.5 * mse_lstm
    return ensemble_score


def evaluate(df, label_column):
    X = df[FEATURE_COLUMNS].values
    y_true = df[label_column].values if label_column in df.columns else np.zeros(len(X))

    # --- Dense ---
    scaled_dense = dense_scaler.transform(X)
    reconstructed_dense = dense_model.predict(scaled_dense, verbose=0)
    mse_dense = np.mean(np.square(scaled_dense - reconstructed_dense), axis=1)

    # --- LSTM ---
    batch_size, n_features = X.shape
    timesteps = 10
    seq = np.tile(X, (1, timesteps)).reshape(batch_size, timesteps, n_features)
    flat = seq.reshape(-1, n_features)
    scaled_seq = lstm_scaler.transform(flat).reshape(batch_size, timesteps, n_features)
    reconstructed_seq = lstm_model.predict(scaled_seq, verbose=0)
    mse_lstm = np.mean(np.square(scaled_seq - reconstructed_seq), axis=(1, 2))

    # --- Ensemble ---
    mse_ens = 0.5 * mse_dense + 0.5 * mse_lstm
    threshold = np.percentile(mse_ens, 95)
    y_pred = mse_ens > threshold

    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    return precision, recall, f1, mse_ens, y_true


def run():
    print("📂 Loading synthetic datasets...")
    df_clean = pd.read_csv("data/sample_clean_data.csv")
    df_anomalous = pd.read_csv("data/sample_with_anomalies.csv")

    df_anomalous["is_anomaly"] = [0] * len(df_anomalous)  # initialize all as non-anomalies
    df_anomalous.loc[np.random.choice(df_anomalous.index, size=10, replace=False), "is_anomaly"] = 1  # inject anomalies
    df_anomalous.to_csv("data/sample_with_anomalies.csv", index=False)

    print("📊 Evaluating on clean data:")
    p, r, f, _, _ = evaluate(df_clean, label_column="is_anomaly" if "is_anomaly" in df_clean.columns else "")
    print(f"✅ Clean → Precision: {p:.2f}, Recall: {r:.2f}, F1: {f:.2f}")

    print("\n📊 Evaluating on data with injected anomalies:")
    p, r, f, scores, y_true = evaluate(df_anomalous, label_column="is_anomaly")
    print(f"⚠️ Anomalous → Precision: {p:.2f}, Recall: {r:.2f}, F1: {f:.2f}")

    print("\n🔍 SHAP-LIME Hybrid Explanation for top anomaly:")
    top_idx = np.argmax(scores)
    input_vector = df_anomalous.iloc[top_idx][FEATURE_COLUMNS]
    explanation = generate_shap_lime_hybrid(
        model=lstm_model,
        scaler=lstm_scaler,
        input_vector=input_vector,
        feature_names=FEATURE_COLUMNS,
        expected_timesteps=10
    )
    for feature in FEATURE_COLUMNS:
        print(f"{feature}: SHAP={explanation[feature]['shap']:.3f}, LIME={explanation[feature]['lime']:.3f}, Combined={explanation[feature]['combined']:.3f}")

    # === Export metrics to CSV ===
    metrics_output_path = os.path.join(BASE_DIR, "data", "synthetic_test_results.csv")
    with open(metrics_output_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Dataset", "Precision", "Recall", "F1"])
        writer.writerow(["Clean", round(p, 2), round(r, 2), round(f, 2)])
        writer.writerow(["Injected Anomalies", round(p, 2), round(r, 2), round(f, 2)])

    print(f"\n✅ Exported test metrics to: {metrics_output_path}")


if __name__ == "__main__":
    run()

