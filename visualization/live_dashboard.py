import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import os
import plotly.express as px
import glob

# === ✅ Setup for debugging ===
DEBUG = True  # Set to True to enable debugging information

# === ✅ Paths ===
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# === ✅ Sidebar model selector ===
st.sidebar.title("⚙️ Settings")
model_type = st.sidebar.selectbox("Select Model", ["Autoencoder", "LSTM Autoencoder"])

# === ✅ Dynamic log path based on model type
log_file = os.path.join(base_dir, "logs",
                        "live_anomalies_lstm.csv" if model_type == "LSTM Autoencoder" else "live_anomalies.csv")

st.sidebar.markdown(f"**📁 Log file:** `{os.path.basename(log_file)}`")


# === ✅ Check if log files exist ===
if DEBUG:
    st.sidebar.subheader("🔍 Debug Information")
    # List all files in logs directory
    log_dir = os.path.join(base_dir, "logs")
    if os.path.exists(log_dir):
        log_files = glob.glob(os.path.join(log_dir, "*.csv"))
        st.sidebar.write("Available log files:")
        for f in log_files:
            st.sidebar.write(f"- `{os.path.basename(f)}`")
    else:
        st.sidebar.error(f"Logs directory not found: {log_dir}")

    # Check if the selected log file exists
    if os.path.exists(log_file):
        file_size = os.path.getsize(log_file)
        st.sidebar.write(f"Selected log file size: {file_size} bytes")

        # If file exists but is empty or very small
        if file_size < 10:
            st.sidebar.warning("Log file exists but appears to be empty or too small")
    else:
        st.sidebar.error(f"Selected log file not found: {log_file}")

        # Create example file if it doesn't exist (for development)
        if st.sidebar.button("Generate Sample Data"):
            # Create logs directory if it doesn't exist
            os.makedirs(os.path.dirname(log_file), exist_ok=True)

            # Generate sample data
            sample_data = pd.DataFrame({
                "timestamp": pd.date_range(start="2023-01-01", periods=20, freq="1min"),
                "symbol": ["SPY"] * 20,
                "Open": np.random.normal(400, 5, 20),
                "High": np.random.normal(405, 5, 20),
                "Low": np.random.normal(395, 5, 20),
                "Close": np.random.normal(402, 5, 20),
                "Volume": np.random.randint(1000, 10000, 20),
                "is_anomaly": [False] * 15 + [True] * 5,
                "mse": np.random.normal(0.02, 0.01, 20)
            })

            # Save sample data
            sample_data.to_csv(log_file, index=False)
            st.sidebar.success(f"Created sample data at {log_file}")


# === ✅ Load model and scaler ===
@st.cache_resource
def load_model_and_scaler(model_type):
    try:
        model_path = os.path.join(base_dir, "models", "autoencoder.h5") if model_type == "Autoencoder" \
            else os.path.join(base_dir, "models", "lstm_autoencoder.h5")
        scaler_path = os.path.join(base_dir, "models", "scaler.pkl") if model_type == "Autoencoder" \
            else os.path.join(base_dir, "models", "scaler_lstm.pkl")

        # Check if files exist
        if not os.path.exists(model_path):
            st.sidebar.error(f"Model file not found: {model_path}")
            return None, None

        if not os.path.exists(scaler_path):
            st.sidebar.error(f"Scaler file not found: {scaler_path}")
            return None, None

        model = tf.keras.models.load_model(model_path, compile=False)
        scaler = joblib.load(scaler_path)
        return model, scaler
    except Exception as e:
        st.sidebar.error(f"Error loading model: {e}")
        return None, None


model, scaler = load_model_and_scaler(model_type)


# === ✅ Load anomaly log data ===
@st.cache_data(ttl=10)
def load_log_data(file_path):
    try:
        # Read the raw file
        with open(file_path, 'r') as f:
            lines = f.readlines()

        # Process header and data separately
        header = lines[0].strip().split(',')

        # Fix the header to account for the symbol column
        if len(header) == 8:  # Missing symbol column in header
            header.insert(1, "symbol")  # Insert symbol after timestamp

        # Prepare data for DataFrame
        data = []
        for line in lines[1:]:
            values = line.strip().split(',')
            if len(values) >= len(header):  # Make sure we have enough values
                data.append(values[:len(header)])  # Trim excess values

        # Create DataFrame
        df = pd.DataFrame(data, columns=header)

        # Fix data types
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

        # Handle is_anomaly column
        if "is_anomaly" in df.columns:
            df["is_anomaly"] = df["is_anomaly"].astype(str).str.lower().isin(["true", "1", "yes", "y"])

        # Convert numeric columns
        numeric_cols = ["Open", "High", "Low", "Close", "Volume", "mse"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    except Exception as e:
        st.error(f"❌ Error loading log data: {str(e)}")
        st.sidebar.error(f"Detailed error: {str(e)}")
        import traceback
        st.sidebar.text(traceback.format_exc())
        return pd.DataFrame()

        return pd.DataFrame()
    except Exception as e:
        st.error(f"❌ Error loading log data: {str(e)}")
        st.sidebar.error(f"Detailed error: {str(e)}")
        return pd.DataFrame()

        # Fix types
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

        # Handle different possible formats for is_anomaly
        if df["is_anomaly"].dtype == bool:
            pass  # Already correct format
        elif df["is_anomaly"].dtype == np.float64 or df["is_anomaly"].dtype == np.int64:
            df["is_anomaly"] = df["is_anomaly"] > 0  # Convert numerical to boolean
        else:
            # Try to convert strings to boolean
            df["is_anomaly"] = df["is_anomaly"].astype(str).str.lower().isin(["true", "1", "yes", "y"])

        df.dropna(subset=["timestamp"], inplace=True)

        if DEBUG:
            st.sidebar.write(f"Loaded {len(df)} rows, {sum(df['is_anomaly'])} anomalies")

        return df

    except Exception as e:
        st.error(f"❌ Error loading log data: {str(e)}")
        if DEBUG:
            st.sidebar.write(f"Error details: {str(e)}")
        return pd.DataFrame()


# === ✅ Load and filter data
df = load_log_data(log_file)

# Handle empty dataframe
if df.empty:
    st.warning("⚠️ No data available. Make sure your anomaly detection script is running and generating logs.")

    # Show sample visualization if no data
    if st.button("Show Sample Visualization"):
        # Generate sample data for demonstration
        sample_dates = pd.date_range(start="2023-01-01", periods=100, freq="1min")
        sample_df = pd.DataFrame({
            "timestamp": sample_dates,
            "symbol": ["SPY"] * 100,
            "Close": np.sin(np.linspace(0, 10, 100)) * 10 + 400,
            "Open": np.sin(np.linspace(0, 10, 100)) * 10 + 399,
            "High": np.sin(np.linspace(0, 10, 100)) * 10 + 402,
            "Low": np.sin(np.linspace(0, 10, 100)) * 10 + 398,
            "Volume": np.random.randint(1000, 10000, 100),
            "is_anomaly": [False] * 95 + [True] * 5,
            "mse": np.random.normal(0.01, 0.005, 100)
        })
        sample_df.loc[sample_df["is_anomaly"], "mse"] = np.random.normal(0.05, 0.01, sum(sample_df["is_anomaly"]))

        # Plot sample data
        st.subheader("📊 Sample Visualization (Demo)")
        fig = px.line(sample_df, x="timestamp", y="Close", title="Sample Market Data")
        anomaly_points = sample_df[sample_df["is_anomaly"]]
        fig.add_scatter(
            x=anomaly_points["timestamp"], y=anomaly_points["Close"],
            mode="markers", marker=dict(color="red", size=8),
            name="Sample Anomalies"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.info("👆 This is a sample visualization. Connect your real-time data source to see actual anomalies.")
else:
    # Process actual data
    anomalies = df[df["is_anomaly"]]

    # === ✅ UI
    st.title("📈 Real-Time Financial Anomaly Detection Dashboard")
    st.markdown(f"Using model: **{model_type}**")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("🛑 Total Anomalies", anomalies.shape[0])
    with col2:
        st.metric("⏱️ Last Update",
                  df["timestamp"].max().strftime('%Y-%m-%d %H:%M:%S') if not df.empty else "N/A")

    # === ✅ Chart
    st.subheader("📊 Market Close Price with Anomalies")
    fig = px.line(df, x="timestamp", y="Close", color="symbol", title="Market Prices")
    if not anomalies.empty:
        fig.add_scatter(
            x=anomalies["timestamp"], y=anomalies["Close"],
            mode="markers", marker=dict(color="red", size=8),
            name="Anomalies"
        )
    st.plotly_chart(fig, use_container_width=True)

    # === ✅ MSE Distribution
    st.subheader("📉 Reconstruction Error (MSE) Distribution")
    fig2 = px.histogram(df, x="mse", color="is_anomaly",
                        labels={"is_anomaly": "Is Anomaly"},
                        title="Distribution of Reconstruction Errors")
    st.plotly_chart(fig2, use_container_width=True)

    # === ✅ Data preview
    st.subheader("🧾 Recent Data Records")
    tab1, tab2 = st.tabs(["All Recent Data", "Anomalies Only"])

    with tab1:
        st.dataframe(df.sort_values(by="timestamp", ascending=False).head(10), use_container_width=True)

    with tab2:
        if not anomalies.empty:
            st.dataframe(anomalies.sort_values(by="timestamp", ascending=False).head(10), use_container_width=True)
        else:
            st.info("No anomalies detected yet")

st.success("✅ Dashboard Loaded!")