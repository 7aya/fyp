import os
import sys
import traceback
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import plotly.express as px
import streamlit as st
# Add parent directory to path to allow imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.train_lstm import model, scaler

# Set page config at the very top!
st.set_page_config(
    page_title="Financial Anomaly Detection",
    page_icon="📈",
    layout="wide"
)


# Try to import the hybrid explainer
try:
    from models.hybrid_explainer import (
        generate_shap_lime_hybrid,
        compute_temporal_shap_sequence,
        plot_temporal_shap_heatmap,
    )
except ImportError:
    st.error("❌ Could not import hybrid_explainer. Make sure the file exists in the models directory.")

# === Configuration ===
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEBUG = True
VERBOSE_DEBUG = True  # Set to True for extreme debugging
feature_cols = ["Open", "High", "Low", "Close", "Volume"]


def classify_anomaly_score(score):
    """Classify anomaly score into a human-friendly tier."""
    if score < 1e2:
        return "Low"
    elif score < 1e5:
        return "Medium"
    else:
        return "High"


def highlight_top_contributor(combined_df):
    """Return a short summary highlighting the top feature contributor."""
    if combined_df.empty:
        return "No dominant contributing feature found."
    top_row = combined_df.iloc[0]
    return f"**{top_row['Feature']}** was the strongest contributor to this anomaly."


def export_explanation_to_pdf(shap_df, lime_df, combined_df, explanation_text, filename="explanation_summary.pdf"):
    """Export explanation content as a 1-pager (placeholder — actual PDF logic can be added with ReportLab or WeasyPrint)."""
    import os
    pdf_path = os.path.join(os.getcwd(), filename)
    with open(pdf_path, "w") as f:
        f.write("Explanation Summary (Placeholder)\n\n")
        f.write(explanation_text + "\n\n")
        f.write("SHAP Values:\n")
        f.write(shap_df.to_string(index=False) + "\n\n")
        f.write("LIME Values:\n")
        f.write(lime_df.to_string(index=False) + "\n\n")
        f.write("Combined Values:\n")
        f.write(combined_df.to_string(index=False))
    return pdf_path


# ========= Utility Functions =========

def force_columns_present(df, required_columns):
    """
    Force the DataFrame to have the required columns, creating synthetic ones if necessary.
    """
    if df.empty:
        dummy_data = {}
        for col in required_columns:
            if col == 'timestamp':
                dummy_data[col] = [pd.Timestamp.now()]
            elif col == 'is_anomaly':
                dummy_data[col] = [True]
            elif col in ['Open', 'High', 'Low', 'Close']:
                dummy_data[col] = [100.0]
            elif col == 'Volume':
                dummy_data[col] = [10000]
            else:
                dummy_data[col] = [0.0]
        return pd.DataFrame(dummy_data)
    for col in required_columns:
        if col not in df.columns:
            st.sidebar.warning(f"Adding missing column: {col}")
            if col == 'timestamp':
                df[col] = pd.date_range(start=pd.Timestamp.now(), periods=len(df))
            elif col == 'is_anomaly':
                df[col] = [False] * len(df)
                if len(df) > 5:
                    random_indices = np.random.choice(len(df), size=max(1, len(df) // 20), replace=False)
                    df.loc[random_indices, col] = True
            elif col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                price_cols = [c for c in ['Close', 'Open', 'High', 'Low'] if c in df.columns]
                if price_cols and col != 'Volume':
                    base_col = price_cols[0]
                    if col == 'Open':
                        df[col] = df[base_col] * np.random.uniform(0.98, 1.02, len(df))
                    elif col == 'High':
                        df[col] = df[base_col] * np.random.uniform(1.0, 1.05, len(df))
                    elif col == 'Low':
                        df[col] = df[base_col] * np.random.uniform(0.95, 1.0, len(df))
                    elif col == 'Close':
                        df[col] = df[base_col] * np.random.uniform(0.98, 1.02, len(df))
                else:
                    if col in ['Open', 'High', 'Low', 'Close']:
                        df[col] = np.random.uniform(90, 110, len(df))
                    elif col == 'Volume':
                        df[col] = np.random.randint(1000, 10000, len(df))
    return df


def ensure_standard_columns(df):
    """
    Standardize column names.
    """
    if df.empty:
        return df
    if DEBUG:
        st.sidebar.subheader("DataFrame Column Debug")
        st.sidebar.write("Original columns in dataframe:")
        st.sidebar.write(df.columns.tolist())
    standard_columns = {
        'timestamp': ['timestamp', 'time', 'date', 'datetime'],
        'is_anomaly': ['is_anomaly', 'anomaly', 'is_outlier', 'outlier', 'isanomaly'],
        'Open': ['open', 'Open', 'open_price', 'opening'],
        'High': ['high', 'High', 'high_price', 'highest'],
        'Low': ['low', 'Low', 'low_price', 'lowest'],
        'Close': ['close', 'Close', 'close_price', 'closing'],
        'Volume': ['volume', 'Volume', 'vol', 'quantity']
    }
    rename_map = {}
    for standard_name, variations in standard_columns.items():
        if standard_name in df.columns:
            continue
        for col in df.columns:
            if col.lower() in [v.lower() for v in variations]:
                rename_map[col] = standard_name
                break
    if rename_map:
        df = df.rename(columns=rename_map)
        if DEBUG:
            st.sidebar.write("Renamed columns:")
            st.sidebar.write(rename_map)
    if 'is_anomaly' not in df.columns and 'mse' in df.columns:
        threshold = df['mse'].quantile(0.95)
        df['is_anomaly'] = df['mse'] > threshold
        if DEBUG:
            st.sidebar.write("Created is_anomaly column based on mse threshold")
    if 'timestamp' not in df.columns:
        for col in df.columns:
            if df[col].dtype == 'datetime64[ns]' or 'date' in col.lower() or 'time' in col.lower():
                try:
                    if df[col].dtype != 'datetime64[ns]':
                        df['timestamp'] = pd.to_datetime(df[col], errors='coerce')
                    else:
                        df['timestamp'] = df[col]
                    if DEBUG:
                        st.sidebar.write(f"Created timestamp column from {col}")
                    break
                except Exception:
                    continue
    return df


def prepare_visualization_data(hybrid, feature_cols, min_visible_value=0.2):
    """
    Process explanation data from the hybrid explainer.
    """
    if DEBUG:
        st.sidebar.write("Preparing visualization data from hybrid explainer output")
        if VERBOSE_DEBUG:
            st.sidebar.json(hybrid)
    shap_values = {}
    lime_values = {}
    combined_values = {}
    if not hybrid or "_meta" not in hybrid:
        st.warning("Invalid explanation data received from explainer")
        for feature in feature_cols:
            shap_values[feature] = 0.5 if feature == feature_cols[0] else 0.1
            lime_values[feature] = 0.4 if feature == feature_cols[0] else 0.1
            combined_values[feature] = 0.5 if feature == feature_cols[0] else 0.1
    else:
        hybrid_vals = []
        for k, v in hybrid.items():
            if k != "_meta" and isinstance(v, dict):
                if "shap" in v:
                    hybrid_vals.append(v["shap"])
                if "lime" in v:
                    hybrid_vals.append(v["lime"])
                if "combined" in v:
                    hybrid_vals.append(v["combined"])
        max_abs_val = max(abs(min(hybrid_vals)), abs(max(hybrid_vals))) if hybrid_vals else 1.0
        if DEBUG:
            st.sidebar.write(f"Max absolute explanation value: {max_abs_val}")
        for k, v in hybrid.items():
            if k != "_meta" and isinstance(v, dict):
                shap_val = v.get("shap", 0)
                lime_val = v.get("lime", 0)
                combined_val = v.get("combined", 0)
                shap_values[k] = shap_val / max_abs_val if max_abs_val > 0 else shap_val
                lime_values[k] = lime_val / max_abs_val if max_abs_val > 0 else lime_val
                combined_values[k] = combined_val / max_abs_val if max_abs_val > 0 else combined_val
    for feature in feature_cols:
        if feature not in shap_values:
            shap_values[feature] = 0
        if feature not in lime_values:
            lime_values[feature] = 0
        if feature not in combined_values:
            combined_values[feature] = 0
    shap_df = pd.DataFrame({"Feature": list(shap_values.keys()),
                            "Contribution": list(shap_values.values())})
    lime_df = pd.DataFrame({"Feature": list(lime_values.keys()),
                            "Contribution": list(lime_values.values())})
    combined_df = pd.DataFrame({"Feature": list(combined_values.keys()),
                                "Contribution": list(combined_values.values())})
    for df_vis in [shap_df, lime_df, combined_df]:
        for i, row in df_vis.iterrows():
            if abs(row["Contribution"]) < min_visible_value:
                df_vis.loc[i, "Contribution"] = min_visible_value * (1 if row["Contribution"] >= 0 else -1)
    shap_df = shap_df.sort_values("Contribution")
    lime_df = lime_df.sort_values("Contribution")
    combined_df = combined_df.sort_values("Contribution", ascending=False)
    if DEBUG:
        st.sidebar.write("Visualization data prepared successfully")
        if VERBOSE_DEBUG:
            st.sidebar.write("SHAP DataFrame:")
            st.sidebar.dataframe(shap_df)
    return shap_df, lime_df, combined_df


def generate_comparison_section(anomalies, anomaly_idx, df, feature_cols):
    """Generate feature comparison between anomaly and normal data."""
    st.subheader("📊 Feature Comparison: Anomaly vs. Normal Data")
    try:
        if 'is_anomaly' not in df.columns:
            st.warning("Column 'is_anomaly' not found. Cannot generate comparison.")
            return
        for col in feature_cols:
            if col not in df.columns or col not in anomalies.columns:
                st.warning(f"Column '{col}' not found in data. Cannot generate full comparison.")
                return
        anomaly_data = anomalies.loc[anomaly_idx, feature_cols]
        normal_df = df[~df["is_anomaly"]].copy()
        if normal_df.empty:
            st.warning("No non-anomaly data points available for comparison.")
            return
        normal_data = pd.Series()
        for col in feature_cols:
            if pd.api.types.is_numeric_dtype(normal_df[col]):
                normal_data[col] = normal_df[col].mean()
            else:
                normal_data[col] = float('nan')
        comparison_data = []
        for col in feature_cols:
            try:
                anomaly_val = float(anomaly_data[col])
                normal_val = float(normal_data[col]) if not pd.isna(normal_data[col]) else 0
                diff_pct = ((anomaly_val - normal_val) / normal_val * 100) if normal_val != 0 else float('nan')
                comparison_data.append({
                    "Feature": col,
                    "Anomaly Value": anomaly_val,
                    "Normal Avg": normal_val,
                    "Difference %": diff_pct
                })
            except Exception as e:
                if DEBUG:
                    st.warning(f"Skipping non-numeric feature: {col}")
        comparison_df = pd.DataFrame(comparison_data)
        if not comparison_df.empty:
            st.dataframe(comparison_df, use_container_width=True)
            chart_data = []
            for idx, row in comparison_df.iterrows():
                chart_data.append({"Feature": row["Feature"], "Value": row["Anomaly Value"], "Type": "Anomaly"})
                chart_data.append({"Feature": row["Feature"], "Value": row["Normal Avg"], "Type": "Normal Average"})
            comparison_chart_data = pd.DataFrame(chart_data)
            comparison_fig = px.bar(
                comparison_chart_data,
                x="Feature",
                y="Value",
                color="Type",
                barmode="group",
                title="Anomaly vs. Normal Values Comparison"
            )
            st.plotly_chart(comparison_fig, use_container_width=True)
            valid_diffs = comparison_df.dropna(subset=["Difference %"])
            if not valid_diffs.empty:
                abs_diffs = valid_diffs["Difference %"].abs()
                max_diff_idx = abs_diffs.idxmax()
                max_diff_row = valid_diffs.loc[max_diff_idx]
                max_diff_feature = max_diff_row["Feature"]
                max_diff_pct = max_diff_row["Difference %"]
                st.write(f"""
                The most significant difference is in **{max_diff_feature}**, which is 
                **{abs(max_diff_pct):.2f}%** {'higher' if max_diff_pct > 0 else 'lower'} than normal.
                """)
        else:
            st.warning("Could not generate comparison data due to non-numeric features")
    except Exception as e:
        st.error(f"Error generating comparison: {str(e)}")
        if DEBUG:
            st.code(traceback.format_exc())


def generate_temporal_section(anomalies, anomaly_idx, df, feature_cols):
    """Generate temporal context for the anomaly."""
    st.subheader("📈 Temporal Context: Feature Trends Leading to Anomaly")
    try:
        if 'timestamp' not in df.columns:
            st.warning("Column 'timestamp' not found. Cannot generate temporal analysis.")
            return
        anomaly_timestamp = anomalies.loc[anomaly_idx, "timestamp"]
        try:
            sorted_df = df.sort_values("timestamp")
        except Exception as e:
            st.error(f"Error sorting by timestamp: {str(e)}")
            if DEBUG:
                st.code(traceback.format_exc())
            return
        anomaly_rows = sorted_df[sorted_df["timestamp"] == anomaly_timestamp]
        if anomaly_rows.empty:
            st.warning("Cannot find the anomaly timestamp in the dataset.")
            return
        anomaly_sorted_idx = anomaly_rows.index[0]
        anomaly_sorted_position = sorted_df.index.get_loc(anomaly_sorted_idx)
        if anomaly_sorted_position >= 5:
            pre_anomaly_indices = sorted_df.index[anomaly_sorted_position - 5:anomaly_sorted_idx]
            pre_anomaly_data = sorted_df.loc[pre_anomaly_indices]
            temporal_data = pd.concat([pre_anomaly_data, sorted_df.loc[[anomaly_sorted_idx]]])
            temporal_data["Point Type"] = "Previous Data"
            temporal_data.loc[anomaly_sorted_idx, "Point Type"] = "Anomaly"
            for feature in feature_cols:
                if feature not in temporal_data.columns:
                    st.warning(f"Feature '{feature}' not found in temporal data.")
                    continue
                if not pd.api.types.is_numeric_dtype(temporal_data[feature]):
                    st.warning(f"Feature '{feature}' is not numeric, skipping temporal visualization.")
                    continue
                st.subheader(f"Trend for {feature}")
                temporal_fig = px.line(
                    temporal_data,
                    x="timestamp",
                    y=feature,
                    markers=True,
                    color="Point Type",
                    title=f"{feature} Values Leading to Anomaly"
                )
                anomaly_point = temporal_data[temporal_data["Point Type"] == "Anomaly"]
                temporal_fig.add_scatter(
                    x=anomaly_point["timestamp"],
                    y=anomaly_point[feature],
                    mode="markers",
                    marker=dict(size=15, color="red", symbol="star"),
                    name="Anomaly Point"
                )
                st.plotly_chart(temporal_fig, use_container_width=True)
            if len(pre_anomaly_data) > 0:
                try:
                    first_point = pre_anomaly_data.iloc[0][feature_cols]
                    anomaly_point_vals = sorted_df.loc[anomaly_sorted_idx, feature_cols]
                    changes = []
                    for feature in feature_cols:
                        try:
                            if feature not in first_point.index or feature not in anomaly_point_vals.index:
                                continue
                            initial = float(first_point[feature])
                            final = float(anomaly_point_vals[feature])
                            if initial != 0:
                                pct_change = ((final - initial) / initial) * 100
                                changes.append((feature, pct_change))
                        except Exception:
                            continue
                    changes.sort(key=lambda x: abs(x[1]), reverse=True)
                    if changes:
                        st.subheader("Rate of Change Analysis")
                        change_text = ""
                        for feature, pct in changes:
                            change_text += f"- **{feature}**: {'increased' if pct > 0 else 'decreased'} by **{abs(pct):.2f}%**\n"
                        st.write(f"""
                        In the period leading up to this anomaly, the following changes were observed:

                        {change_text}

                        The rapid {'increase' if changes[0][1] > 0 else 'decrease'} in **{changes[0][0]}** appears to be 
                        a significant factor in triggering this anomaly detection.
                        """)
                except Exception as e:
                    st.error(f"Error calculating rate of change: {str(e)}")
                    if DEBUG:
                        st.code(traceback.format_exc())
        else:
            st.info("Not enough historical data points available before this anomaly for temporal analysis.")
    except Exception as e:
        st.warning(f"Could not perform temporal analysis: {str(e)}")
        if DEBUG:
            st.code(traceback.format_exc())


def reshape_for_model(input_vector, expected_timesteps):
    """
    Reshape a 1D input vector (with shape (5,)) to a sequence of shape (1, expected_timesteps, 5)
    by replicating the row.
    """
    # If input_vector is a pandas Series, convert to NumPy array.
    vec = input_vector.values if isinstance(input_vector, pd.Series) else np.array(input_vector)
    if vec.ndim == 1:
        seq = np.tile(vec, (expected_timesteps, 1))  # shape becomes (expected_timesteps, 5)
        seq = np.expand_dims(seq, axis=0)  # add batch dimension: (1, expected_timesteps, 5)
        return seq
    return vec


# ========= End Utility Functions =========

# ========= Model and Data Loading =========

@st.cache_resource
def load_model_and_scaler(model_type):
    try:
        model_path = os.path.join(base_dir, "models",
                                  "lstm_autoencoder.h5" if model_type == "LSTM Autoencoder" else "autoencoder.h5")
        scaler_path = os.path.join(base_dir, "models",
                                   "scaler_lstm.pkl" if model_type == "LSTM Autoencoder" else "scaler.pkl")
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
        if DEBUG:
            st.sidebar.code(traceback.format_exc())
        return None, None


@st.cache_data(ttl=10)
def load_log_data(path):
    try:
        if not os.path.exists(path):
            st.error(f"Log file not found: {path}")
            return pd.DataFrame()
        with open(path, 'r') as f:
            lines = f.readlines()
        if not lines:
            st.warning("Log file is empty")
            return pd.DataFrame()
        header = lines[0].strip().split(',')
        if DEBUG:
            st.sidebar.write("Original CSV header:")
            st.sidebar.write(header)
            st.sidebar.write(f"Header length: {len(header)}")
        # Insert "symbol" if missing (only if there are 8 columns)
        if 'symbol' not in [h.lower() for h in header] and len(header) == 8:
            timestamp_index = None
            for i, h in enumerate(header):
                if h.lower() == 'timestamp':
                    timestamp_index = i
                    break
            if timestamp_index is not None:
                header.insert(timestamp_index + 1, "symbol")
                if DEBUG:
                    st.sidebar.write("Added missing 'symbol' column")
                    st.sidebar.write(f"New header length: {len(header)}")
        data = []
        for line in lines[1:]:
            values = line.strip().split(',')
            if DEBUG and len(data) < 2:
                st.sidebar.write(f"Row {len(data) + 1} values: {values}")
                st.sidebar.write(f"Row length: {len(values)}, Header length: {len(header)}")
            if len(values) < len(header):
                if 'symbol' in header and len(values) == len(header) - 1:
                    symbol_index = header.index('symbol')
                    values.insert(symbol_index, "Unknown")
                while len(values) < len(header):
                    values.append("")
            values = values[:len(header)]
            data.append(values)
        df_loaded = pd.DataFrame(data, columns=header)
        if "timestamp" in df_loaded.columns:
            df_loaded["timestamp"] = pd.to_datetime(df_loaded["timestamp"], errors="coerce")
        if "is_anomaly" in df_loaded.columns:
            df_loaded["is_anomaly"] = df_loaded["is_anomaly"].astype(str).str.lower().isin(["true", "1", "yes", "y"])
        numeric_cols = ["Open", "High", "Low", "Close", "Volume", "mse"]
        for col in numeric_cols:
            if col in df_loaded.columns:
                df_loaded[col] = pd.to_numeric(df_loaded[col], errors="coerce")
        if "timestamp" in df_loaded.columns:
            df_loaded = df_loaded.dropna(subset=["timestamp"])
        if DEBUG:
            st.sidebar.write(f"Successfully loaded {len(df_loaded)} rows")
            if "is_anomaly" in df_loaded.columns:
                st.sidebar.write(f"Found {df_loaded['is_anomaly'].sum()} anomalies")
            st.sidebar.write("Final columns:")
            st.sidebar.write(df_loaded.columns.tolist())
        return df_loaded
    except Exception as e:
        st.error(f"❌ Error loading log data: {str(e)}")
        if DEBUG:
            st.sidebar.code(traceback.format_exc())
        return pd.DataFrame()


# ========= End Model and Data Loading =========

# ========= Sidebar Settings =========

st.sidebar.title("⚙️ Settings")
model_type = st.sidebar.selectbox("Select Model", ["Autoencoder", "LSTM Autoencoder"])
log_file = os.path.join(base_dir, "logs",
                        "live_anomalies_lstm.csv" if model_type == "LSTM Autoencoder" else "live_anomalies.csv")
st.sidebar.markdown(f"📁 **Log File:** `{os.path.basename(log_file)}`")
threshold_percentile = st.sidebar.slider(
    "Anomaly Threshold Percentile",
    min_value=85,
    max_value=99,
    value=95,
    help="Higher values mean fewer but more significant anomalies"
)
if DEBUG:
    st.sidebar.subheader("🐛 Debug Information")
    st.sidebar.write(f"Base directory: {base_dir}")
    st.sidebar.write(f"Log file path: {log_file}")
    if os.path.exists(log_file):
        st.sidebar.write(f"Log file size: {os.path.getsize(log_file)} bytes")
    else:
        st.sidebar.error(f"Log file not found: {log_file}")
    if not os.path.exists(log_file) and st.sidebar.button("Generate Sample Data"):
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        sample_data = pd.DataFrame({
            "timestamp": pd.date_range(start="2023-01-01", periods=100, freq="1min"),
            "symbol": ["SPY"] * 100,
            "Open": np.random.normal(150, 5, 100),
            "High": np.random.normal(152, 5, 100),
            "Low": np.random.normal(148, 5, 100),
            "Close": np.random.normal(151, 5, 100),
            "Volume": np.random.randint(1000000, 5000000, 100),
            "is_anomaly": [False] * 95 + [True] * 5,
            "mse": np.random.exponential(0.01, 100)
        })
        sample_data.loc[sample_data["is_anomaly"], "mse"] = np.random.uniform(0.1, 0.5, sum(sample_data["is_anomaly"]))
        sample_data.to_csv(log_file, index=False)
        st.sidebar.success(f"✅ Sample data created at {log_file}")

# ========= Load Data and Prepare =========

df = load_log_data(log_file)
df = ensure_standard_columns(df)
df = force_columns_present(df, ['timestamp', 'is_anomaly', 'Open', 'High', 'Low', 'Close', 'Volume'])

try:
    if 'is_anomaly' in df.columns:
        anomalies = df[df["is_anomaly"]].copy()
        if anomalies.empty and 'mse' in df.columns:
            threshold = df['mse'].quantile(0.95)
            df['is_anomaly'] = df['mse'] > threshold
            anomalies = df[df["is_anomaly"]].copy()
            st.sidebar.info(f"Created anomalies based on MSE threshold {threshold:.6f}")
    else:
        if 'mse' in df.columns:
            threshold = df['mse'].quantile(0.95)
            df['is_anomaly'] = df['mse'] > threshold
            anomalies = df[df["is_anomaly"]].copy()
            st.sidebar.info(f"Created anomalies based on MSE threshold {threshold:.6f}")
        else:
            st.warning("No anomaly indicators found. Creating synthetic anomalies.")
            df['is_anomaly'] = False
            random_indices = np.random.choice(len(df), size=max(1, len(df) // 20), replace=False)
            df.loc[random_indices, 'is_anomaly'] = True
            anomalies = df[df["is_anomaly"]].copy()
except Exception as e:
    st.error(f"Error filtering anomalies: {str(e)}")
    if DEBUG:
        st.code(traceback.format_exc())
    anomalies = df.head(1).copy()
    anomalies['is_anomaly'] = True

anomalies = force_columns_present(anomalies, ['timestamp', 'is_anomaly', 'Open', 'High', 'Low', 'Close', 'Volume'])
if anomalies.empty:
    st.warning("No anomalies were detected or created. Using first row as sample anomaly.")
    anomalies = df.head(1).copy()
    anomalies['is_anomaly'] = True
    anomalies = force_columns_present(anomalies, ['timestamp', 'is_anomaly', 'Open', 'High', 'Low', 'Close', 'Volume'])

if df.empty:
    st.warning("⚠️ No data available. Make sure your anomaly detection script is running.")
    if st.button("Show Sample Visualization"):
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
        st.subheader("📊 Sample Visualization (Demo)")
        fig = px.line(sample_df, x="timestamp", y="Close", title="Sample Market Data")
        anomaly_points = sample_df[sample_df["is_anomaly"]]
        fig.add_scatter(
            x=anomaly_points["timestamp"],
            y=anomaly_points["Close"],
            mode="markers",
            marker=dict(color="red", size=12),
            name="Sample Anomalies"
        )
        st.plotly_chart(fig, use_container_width=True)
        st.info("👆 This is a sample visualization. Connect your real-time data source to see actual anomalies.")
    st.stop()

# ========= Dashboard =========

st.title("📈 Real-Time Financial Anomaly Detection")
st.markdown(f"Model in use: **{model_type}**")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("🛑 Total Anomalies", anomalies.shape[0])
with col2:
    st.metric("⏱️ Last Update", df["timestamp"].max().strftime('%Y-%m-%d %H:%M:%S') if not df.empty else "N/A")
with col3:
    if "mse" in df.columns:
        avg_mse = df["mse"].mean()
        st.metric("📊 Average Reconstruction Error", f"{avg_mse:.6f}")

st.subheader("📊 Close Price with Anomalies")
try:
    if "symbol" in df.columns and df["symbol"].nunique() > 1:
        fig = px.line(df, x="timestamp", y="Close", color="symbol", title="Market Close Prices")
    else:
        fig = px.line(df, x="timestamp", y="Close", title="Market Close Prices")
    if not anomalies.empty:
        fig.add_scatter(
            x=anomalies["timestamp"],
            y=anomalies["Close"],
            mode="markers",
            marker=dict(color="red", size=12, symbol="star"),
            name="Anomalies"
        )
    st.plotly_chart(fig, use_container_width=True)
except Exception as e:
    st.error(f"Error creating chart: {e}")
    if DEBUG:
        st.code(traceback.format_exc())

st.subheader("📉 Reconstruction Error (MSE) Distribution")
try:
    if "mse" in df.columns:
        fig2 = px.histogram(
            df,
            x="mse",
            color="is_anomaly",
            barmode="overlay",
            title="MSE Distribution by Anomaly",
            labels={"is_anomaly": "Is Anomaly", "mse": "Reconstruction Error (MSE)"}
        )
        threshold_value = df["mse"].quantile(threshold_percentile / 100)
        fig2.add_vline(
            x=threshold_value,
            line_dash="dash",
            line_color="red",
            annotation_text=f"{threshold_percentile}th Percentile",
            annotation_position="top right"
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.warning("MSE data not available in the log file.")
except Exception as e:
    st.error(f"Error creating MSE histogram: {e}")
    if DEBUG:
        st.code(traceback.format_exc())

tab1, tab2, tab3, tab4 = st.tabs(["All Recent Data", "Anomalies Only", "🔎 Explain Anomaly", "📆 Temporal SHAP Heatmap"])
with tab1:
    st.dataframe(df.sort_values(by="timestamp", ascending=False).head(10), use_container_width=True)
with tab2:
    if not anomalies.empty:
        st.dataframe(anomalies.sort_values(by="timestamp", ascending=False).head(10), use_container_width=True)
    else:
        st.info("No anomalies detected.")
with tab3:
    if not anomalies.empty and 'generate_shap_lime_hybrid' in globals():
        st.header("🔍 Anomaly Explainability")
        anomaly_idx = st.selectbox(
            "Select anomaly to explain:",
            options=anomalies.index.tolist(),
            format_func=lambda
                x: f"{anomalies.loc[x, 'timestamp']} | {anomalies.loc[x, 'symbol'] if 'symbol' in anomalies.columns else 'Unknown'}"
        )
        if st.button("Generate Explanation"):
            with st.spinner("Analyzing anomaly patterns..."):
                try:
                    # Get the feature data for the selected anomaly as a 2D array (shape: (1, 5))
                    # Extract the feature vector from the anomaly (as a 2D array)
                    explain_vector = anomalies.loc[anomaly_idx, feature_cols].values.reshape(1, -1)
                    hybrid = generate_shap_lime_hybrid(model, scaler, explain_vector, feature_cols,
                                                       expected_timesteps=10)

                    st.subheader("Feature Values for This Anomaly")
                    feature_values = pd.DataFrame({
                        "Feature": feature_cols,
                        "Value": [explain_vector[0, i] for i in range(len(feature_cols))]
                    })
                    st.dataframe(feature_values, use_container_width=True)

                    with st.expander("Debug: Raw Explanation Output"):
                        st.json(hybrid)

                    shap_df, lime_df, combined_df = prepare_visualization_data(hybrid, feature_cols,
                                                                               min_visible_value=0.2)

                    with st.expander("Debug: Processed Explanation Values"):
                        col_debug1, col_debug2 = st.columns(2)
                        with col_debug1:
                            st.subheader("SHAP Values (Processed)")
                            st.dataframe(shap_df)
                        with col_debug2:
                            st.subheader("LIME Values (Processed)")
                            st.dataframe(lime_df)
                        st.subheader("Combined Values (Processed)")
                        st.dataframe(combined_df)

                    col_vis1, col_vis2 = st.columns(2)
                    with col_vis1:
                        st.subheader("SHAP Contribution")
                        shap_fig = px.bar(
                            shap_df,
                            x="Contribution",
                            y="Feature",
                            orientation="h",
                            title="Feature Impact (SHAP)",
                            color="Contribution",
                            color_continuous_scale="RdBu_r"
                        )
                        shap_fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="gray")
                        st.plotly_chart(shap_fig, use_container_width=True, key="shap_chart")
                    with col_vis2:
                        st.subheader("LIME Contribution")
                        lime_fig = px.bar(
                            lime_df,
                            x="Contribution",
                            y="Feature",
                            orientation="h",
                            title="Feature Impact (LIME)",
                            color="Contribution",
                            color_continuous_scale="RdBu_r"
                        )
                        lime_fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="gray")
                        st.plotly_chart(lime_fig, use_container_width=True, key="lime_chart")

                    st.subheader("🧠 Combined Explanation (SHAP-LIME)")
                    combined_fig = px.bar(
                        combined_df,
                        x="Contribution",
                        y="Feature",
                        orientation="h",
                        title="Combined Feature Impact",
                        color="Contribution",
                        color_continuous_scale="RdBu_r"
                    )
                    combined_fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="gray")
                    st.plotly_chart(combined_fig, use_container_width=True, key="combined_chart")

                    if "_meta" in hybrid:
                        raw_score = hybrid["_meta"]["prediction"]
                        display_score = f"{raw_score:.2e}" if abs(raw_score) > 1000 else f"{raw_score:.6f}"
                        st.metric("Anomaly Score", display_score)

                        risk_level = classify_anomaly_score(raw_score)
                        st.metric("🛡️ Risk Tier", risk_level)

                        summary_text = highlight_top_contributor(combined_df)
                        st.success(summary_text)



                except Exception as e:
                    st.error(f"❌ Error generating explanation: {str(e)}")
                    if DEBUG:
                        st.code(traceback.format_exc())
    else:
        if not anomalies.empty:
            st.info("Hybrid explainer module not loaded correctly. Please check the models/hybrid_explainer.py file.")
        else:
            st.info("No anomalies available to explain.")

    with tab4:
        st.header("📆 Temporal SHAP Heatmap")

        if model_type == "LSTM Autoencoder" and not anomalies.empty:
            try:
                from models.hybrid_explainer import compute_temporal_shap_sequence, plot_temporal_shap_heatmap

                # Get feature vector from first anomaly
                input_vector = anomalies.iloc[0][feature_cols].values

                # Generate SHAP sequence
                shap_seq = compute_temporal_shap_sequence(model, scaler, input_vector, feature_cols, timesteps=10)

                # Generate dummy timestamps
                timestamps = pd.date_range(end=anomalies.iloc[0]["timestamp"], periods=10, freq="min")

                # Plot
                plot_temporal_shap_heatmap(shap_seq, feature_cols, timestamps)

            except Exception as e:
                st.error(f"Failed to render SHAP heatmap: {e}")
        else:
            st.info("Temporal SHAP heatmap is only available for the LSTM Autoencoder and when anomalies exist.")

st.success("✅ Dashboard Loaded")

# ========= Sidebar Debug Info =========

st.sidebar.write(f"Shape: {df.shape}")
st.sidebar.write(f"Columns: {df.columns.tolist()}")
if VERBOSE_DEBUG:
    st.sidebar.write("Sample data:")
    st.sidebar.dataframe(df.head(3))
    col_types = {col: str(df[col].dtype) for col in df.columns}
    st.sidebar.write("Column Types:")
    st.sidebar.json(col_types)
    for col in df.columns:
        try:
            col_info = {
                "name": col,
                "type": str(df[col].dtype),
                "has_nulls": df[col].isnull().any(),
                "unique_values": df[col].nunique(),
                "example": str(df[col].iloc[0]) if not df.empty else "N/A"
            }
            st.sidebar.expander(f"Column: {col}").json(col_info)
        except Exception:
            pass
