import os
import pandas as pd
import numpy as np
import yfinance as yf
import joblib
from sklearn.preprocessing import StandardScaler
from models.temporal_features import add_temporal_features


def fetch_stock_data(ticker="AAPL", period="7d", interval="1m"):
    """
    Fetch historical stock data using yfinance while ensuring `timestamp` is included.

    Yahoo Finance has a limit on 1-minute data: only up to 7 days.

    :param ticker: Stock symbol (e.g., 'AAPL' for Apple)
    :param period: How far back to get data ('7d' for 7 days, '30d' for 30 days)
    :param interval: Data interval ('1m' for 1-minute, '1h' for hourly, '1d' for daily)
    :return: Pandas DataFrame of historical stock data
    """
    try:
        # ✅ Adjust period if using '1m' interval to avoid Yahoo restriction
        if interval == "1m" and period not in ["1d", "2d", "3d", "7d"]:
            print("⚠️ Yahoo Finance restricts 1-minute data to a maximum of 7 days. Adjusting period to '7d'.")
            period = "7d"

        stock = yf.Ticker(ticker)
        df = stock.history(period=period, interval=interval)

        # ✅ Ensure timestamp exists
        if df.empty:
            raise ValueError("❌ No data fetched from Yahoo Finance. Check the stock symbol or API.")

        df.reset_index(inplace=True)
        df.rename(columns={"Datetime": "timestamp"}, inplace=True)
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

        # ✅ Drop any rows with missing timestamps
        df.dropna(subset=["timestamp"], inplace=True)

        print(f"✅ Fetched {len(df)} data points for {ticker}.")
        return df
    except Exception as e:
        print(f"❌ Error fetching data: {e}")
        return None  # ✅ Prevents crashing if data fetch fails


def preprocess_data(df):
    """
    Preprocess financial data for anomaly detection.

    :param df: Raw financial data
    :return: Processed DataFrame
    """
    if df is None or df.empty:
        raise ValueError("❌ Error: Received an empty or invalid DataFrame.")

    # Select only necessary columns
    selected_columns = ["timestamp", "Open", "High", "Low", "Close", "Volume"]
    df = df[selected_columns].copy()  # Prevent SettingWithCopyWarning

    # Handle missing values
    df.ffill(inplace=True)  # Fill forward for any missing values

    # Normalize price columns using Min-Max Scaling
    price_columns = ["Open", "High", "Low", "Close"]
    df[price_columns] = (df[price_columns] - df[price_columns].min()) / (df[price_columns].max() - df[price_columns].min())

    # Log-transform the Volume column to reduce skewness
    df["Volume"] = np.log1p(df["Volume"])

    print(f"✅ Processed data with {len(df)} records.")
    return df


def save_processed_data(df, filename="../data/processed_data.csv"):
    """
    Saves the processed data to a CSV file.

    :param df: DataFrame containing processed data
    :param filename: Path to save the processed data
    """
    df.to_csv(filename, index=False)
    print(f"✅ Processed data saved to {filename}")


if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)  # ✅ Ensure `data/` directory exists

    # ✅ Step 1: Fetch & Save Raw Stock Data
    df = fetch_stock_data()
    if df is None:
        raise RuntimeError("❌ Failed to fetch stock data. Exiting script.")

    raw_data_path = os.path.join(data_dir, "raw_data.csv")
    df.to_csv(raw_data_path, index=False)
    print(f"✅ Raw data saved to {raw_data_path}")

    # ✅ Step 2: Process Data & Save
    df = preprocess_data(df)
    processed_data_path = os.path.join(data_dir, "processed_data.csv")
    df.to_csv(processed_data_path, index=False)
    print(f"✅ Processed data saved to {processed_data_path}")

    # ✅ Step 3: Apply Temporal Features
    df = add_temporal_features(df)
    processed_features_path = os.path.join(data_dir, "processed_data_with_features.csv")
    df.to_csv(processed_features_path, index=False)
    print(f"✅ Processed data with features saved to {processed_features_path}")

    # ✅ Step 4: Standardize Data (Only Model Features)
    original_feature_cols = ["Open", "High", "Low", "Close", "Volume"]
    df_filtered = df[original_feature_cols]  # Remove extra features

    scaler = StandardScaler()
    df_scaled = scaler.fit_transform(df_filtered)

    # ✅ Save Scaler
    scaler_path = os.path.join(base_dir, "models", "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    print(f"✅ Updated scaler.pkl saved at {scaler_path}")
