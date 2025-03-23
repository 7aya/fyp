import os
import shap
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import matplotlib

matplotlib.use("TkAgg")  # Force a compatible Matplotlib backend
import matplotlib.pyplot as plt


def load_model_and_data():
    """
    Load trained Autoencoder model and data for explainability.
    :return: autoencoder model, scaler, original data, and scaled data
    """
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    model_path = os.path.join(base_dir, "models", "autoencoder.h5")
    scaler_path = os.path.join(base_dir, "models", "scaler.pkl")
    data_path = os.path.join(base_dir, "data", "processed_data_with_features.csv")  # ✅ Correct processed data

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Error: {model_path} not found. Run `models/anomaly_detection.py` first.")

    autoencoder = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)

    df = pd.read_csv(data_path)
    original_data = df.copy()

    # ✅ Drop unnecessary columns (keep only the columns used during training)
    columns_used_during_training = scaler.feature_names_in_  # ✅ Get feature names from the saved scaler
    df = df[columns_used_during_training]

    # ✅ Ensure the feature order is the same as during training
    df = df[scaler.feature_names_in_]

    data_scaled = scaler.transform(df)

    print(f"✅ Loaded Autoencoder from {model_path}")
    print(f"✅ Loaded Scaler from {scaler_path}")
    print(f"✅ Loaded Data from {data_path}")

    return autoencoder, scaler, original_data, data_scaled


def explain_with_shap(autoencoder, data_scaled, original_data, scaler):
    """
    Use SHAP to explain the Autoencoder's anomaly detection.
    """
    print("🔍 Generating SHAP explanations...")

    # ✅ Check that scaler is defined
    if scaler is None:
        raise ValueError("❌ Error: Scaler is not defined!")

    # ✅ Ensure SHAP receives properly scaled data
    explainer = shap.KernelExplainer(autoencoder.predict, data_scaled[:100])
    shap_values = explainer.shap_values(data_scaled[:5])

    # ✅ Ensure proper shape
    shap_values = np.array(shap_values)
    if shap_values.ndim == 3:
        shap_values = np.mean(shap_values, axis=1)

    feature_names = original_data.columns[1:]  # Exclude timestamp
    df_scaled = pd.DataFrame(data_scaled[:5], columns=feature_names[: data_scaled.shape[1]])

    shap.summary_plot(shap_values, df_scaled)
    print("✅ SHAP explanations generated successfully.")



if __name__ == "__main__":
    autoencoder, scaler, original_data, data_scaled = load_model_and_data()
    explain_with_shap(autoencoder, data_scaled, original_data, scaler)

