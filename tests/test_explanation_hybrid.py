# tests/test_explanation_hybrid.py
import os
import pandas as pd
import joblib
import numbers
import tensorflow as tf
from models.hybrid_explainer import generate_shap_lime_hybrid


def test_generate_shap_lime_hybrid():
    # ===  Resolve base paths
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    log_path = os.path.join(base_dir, "logs", "live_anomalies.csv")
    model_path = os.path.join(base_dir, "models", "autoencoder.h5")
    scaler_path = os.path.join(base_dir, "models", "scaler.pkl")

    # ===  Check that necessary files exist
    assert os.path.exists(log_path), f"Missing log file: {log_path}"
    assert os.path.exists(model_path), f"Missing model file: {model_path}"
    assert os.path.exists(scaler_path), f"Missing scaler file: {scaler_path}"

    # ===  Load anomaly data safely
    df = pd.read_csv(log_path, on_bad_lines="skip")
    df = df[df["is_anomaly"].astype(str).str.lower().isin(["true", "1", "yes", "y"])]
    assert not df.empty, "No anomalies found in the log file."

    anomaly = df.iloc[0]
    feature_cols = ["Open", "High", "Low", "Close", "Volume"]
    input_vector = anomaly[feature_cols]

    # === Load model and scaler
    model = tf.keras.models.load_model(model_path, compile=False)
    scaler = joblib.load(scaler_path)

    # ===  Run hybrid explanation
    hybrid_output = generate_shap_lime_hybrid(model, scaler, input_vector, feature_cols)

    # Test structure and types
    assert isinstance(hybrid_output, dict), "Expected hybrid explanation to be a dictionary"

    # Check that all feature columns are in the output
    assert all(col in hybrid_output for col in feature_cols), "Missing expected features in hybrid output"

    # Check that each feature has the right components
    expected_keys = ["shap", "shap_normalized", "lime", "combined"]
    for feature, explanation in hybrid_output.items():
        if feature == "_meta":
            # Skip metadata
            continue

        assert isinstance(explanation, dict), f"Feature {feature} explanation should be a dictionary"
        assert all(key in explanation for key in expected_keys), f"Missing explanation components for {feature}"
        assert all(isinstance(val, numbers.Number) for val in
                   explanation.values()), f"Explanation values for {feature} should be numeric"

    # Check metadata
    assert "_meta" in hybrid_output, "Missing metadata in hybrid output"
    assert "prediction" in hybrid_output["_meta"], "Missing prediction value in metadata"
    assert isinstance(hybrid_output["_meta"]["prediction"], numbers.Number), "Prediction should be numeric"