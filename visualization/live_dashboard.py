import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
from datetime import datetime


# === Paths ===
log_file = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "logs", "live_anomalies.csv"))


# === Load Data ===
def load_log_data():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    log_file = os.path.join(base_dir, "logs", "live_anomalies.csv")

    try:
        df = pd.read_csv(
            log_file,
            names=["timestamp", "symbol", "Open", "High", "Low", "Close", "Volume", "is_anomaly", "mse"],
            header=0,  # Skip the header row in case it's duplicated
            on_bad_lines='skip',  # Skip malformed lines safely (Pandas 1.3+)
        )
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df.dropna(subset=['timestamp'], inplace=True)  # Drop rows with invalid timestamps
        return df
    except Exception as e:
        st.error(f"❌ Error reading log file: {e}")
        return pd.DataFrame()



# === Streamlit Dashboard ===
st.set_page_config(page_title="Live Anomaly Dashboard", layout="wide")
st.title("📡 Live Financial Anomaly Detection")

# Load anomaly logs
df = load_log_data()

if not df.empty:
    st.sidebar.header("🔎 Filter Options")
    symbols = df["symbol"].unique().tolist()
    selected_symbols = st.sidebar.multiselect("Select Symbols", symbols, default=symbols)

    filtered_df = df[df["symbol"].isin(selected_symbols)]

    st.metric("Total Anomalies Detected", int(filtered_df["is_anomaly"].sum()))
    st.metric("Last Update", filtered_df["timestamp"].max().strftime("%Y-%m-%d %H:%M:%S"))

    st.subheader("📈 Price Chart with Anomalies")

    for symbol in selected_symbols:
        symbol_df = filtered_df[filtered_df["symbol"] == symbol]
        fig = px.line(symbol_df, x="timestamp", y="Close", title=f"{symbol} Price with Anomalies")
        anomalies = symbol_df[symbol_df["is_anomaly"] == True]
        fig.add_scatter(x=anomalies["timestamp"], y=anomalies["Close"], mode="markers",
                        marker=dict(color="red", size=8), name="Anomaly")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("📋 Latest Anomalies")
    st.dataframe(filtered_df[filtered_df["is_anomaly"] == True].sort_values(by="timestamp", ascending=False).head(10))

else:
    st.info("No anomaly data to display yet.")

st.sidebar.markdown("🕒 This dashboard refreshes every minute.")
