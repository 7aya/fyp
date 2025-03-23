import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import os
import plotly.express as px

# Load model and data
@st.cache_resource(show_spinner=False)
def load_model_and_data():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    model_path = os.path.join(base_dir, "models", "autoencoder.h5")
    scaler_path = os.path.join(base_dir, "models", "scaler.pkl")
    data_path = os.path.join(base_dir, "data", "processed_data_with_features.csv")  # ✅ Use correct file

    if not os.path.exists(model_path):
        st.error("❌ Model not found. Run `models/anomaly_detection.py` first.")
        return None, None, None, None

    autoencoder = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)

    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)

    original_data = df.copy()
    feature_cols = scaler.feature_names_in_
    df = df[feature_cols]
    data_scaled = scaler.transform(df)

    return autoencoder, scaler, original_data, data_scaled


# Detect anomalies
def detect_anomalies(autoencoder, data_scaled, threshold=None):
    reconstructions = autoencoder.predict(data_scaled)
    mse = np.mean(np.power(data_scaled - reconstructions, 2), axis=1)

    if threshold is None:
        threshold = np.percentile(mse, 95)

    anomalies = mse > threshold
    return anomalies, mse


# 🌟 Streamlit UI
st.set_page_config(page_title="Anomaly Detection Dashboard", layout="wide")
st.title("📈 Real-Time Financial Anomaly Detection")

# Sidebar settings
st.sidebar.markdown("## ⚙️ Settings")
threshold_slider = st.sidebar.slider("Anomaly Threshold (percentile)", 80, 99, 95)

# Load everything
autoencoder, scaler, original_data, data_scaled = load_model_and_data()

if autoencoder is not None:
    anomalies, mse = detect_anomalies(autoencoder, data_scaled, threshold=np.percentile(mse := np.mean(np.square(data_scaled - autoencoder.predict(data_scaled)), axis=1), threshold_slider))
    original_data["Anomaly"] = anomalies.astype(int)
    original_data["Reconstruction Error"] = mse

    st.metric("🚨 Anomalies Detected", int(np.sum(anomalies)))

    # 📊 Plot
    st.subheader("📉 Stock Prices with Anomalies")
    fig = px.line(original_data, x="timestamp", y="Close", title="📊 Close Price Over Time")
    fig.add_scatter(
        x=original_data[anomalies]["timestamp"],
        y=original_data[anomalies]["Close"],
        mode="markers",
        marker=dict(color="red", size=8),
        name="Anomalies"
    )
    st.plotly_chart(fig, use_container_width=True)

    # 📋 Show anomaly table
    with st.expander("🧪 Detected Anomalies Table"):
        st.dataframe(original_data[original_data["Anomaly"] == 1].reset_index(drop=True))

    # 📋 Preview all data
    with st.expander("📄 Preview Full Dataset"):
        st.dataframe(original_data.head(25))

        # Show SHAP summary plot
        st.subheader("🧠 Model Explainability (SHAP)")
        shap_image_path = os.path.join("visualization", "exports", "shap_summary.png")

        if os.path.exists(shap_image_path):
            st.image(shap_image_path, caption="SHAP Summary Plot", use_column_width=True)
        else:
            st.warning("SHAP plot not found. Run `explanation_viz.py` first.")

    # 📥 Export detected anomalies
    csv = original_data[original_data["Anomaly"] == 1].to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Anomalies CSV", csv, "anomalies.csv", "text/csv")

st.success("✅ Dashboard ready!")
