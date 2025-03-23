import os
import shap
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")  # Use non-interactive backend for image export
import matplotlib.pyplot as plt


def load_model_and_data():
    """
    Load trained Autoencoder model and processed financial data.
    """
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    model_path = os.path.join(base_dir, "models", "autoencoder.h5")
    scaler_path = os.path.join(base_dir, "models", "scaler.pkl")
    data_path = os.path.join(base_dir, "data", "processed_data_with_features.csv")

    autoencoder = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    df = pd.read_csv(data_path)

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    original_feature_cols = ["Open", "High", "Low", "Close", "Volume"]
    df_filtered = df[original_feature_cols]
    data_scaled = scaler.transform(df_filtered)

    return autoencoder, scaler, df_filtered, data_scaled


def visualize_shap(autoencoder, data_scaled, feature_names, save_path=None):
    """
    Generate and optionally export SHAP summary plot.
    """
    print("🔍 Generating SHAP visualizations...")

    explainer = shap.KernelExplainer(autoencoder.predict, data_scaled[:100])
    shap_values = explainer.shap_values(data_scaled[:5])

    shap_values = np.array(shap_values)
    if shap_values.ndim == 3:
        shap_values = np.mean(shap_values, axis=1)

    df_plot = pd.DataFrame(data_scaled[:5], columns=feature_names)

    # Create the SHAP summary plot
    shap.summary_plot(shap_values, df_plot, show=False)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
        print(f"✅ SHAP summary plot exported to {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    autoencoder, scaler, original_data, data_scaled = load_model_and_data()
    export_path = "exports/shap_summary.png"
    visualize_shap(autoencoder, data_scaled, original_data.columns, save_path=export_path)
