import pandas as pd
import os


def add_temporal_features(df):
    """
    Adds temporal features to the dataset.
    :param df: Pandas DataFrame with stock price data
    :return: DataFrame with new temporal features
    """
    # ✅ Ensure timestamp exists before processing
    if "timestamp" not in df.columns:
        raise ValueError("Error: 'timestamp' column is missing from the dataset! Check data preprocessing.")

    # ✅ Ensure timestamp is in datetime format
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce', utc=True)

    df['hour'] = df['timestamp'].dt.hour  # Extract hour of the day
    df['day_of_week'] = df['timestamp'].dt.dayofweek  # Extract day of the week

    # Moving average & volatility features
    df['rolling_mean_5'] = df['Close'].rolling(window=5).mean()
    df['rolling_std_5'] = df['Close'].rolling(window=5).std()

    # Price momentum (Relative Strength Index - RSI)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # Fill NaN values created by rolling calculations
    df.fillna(method="bfill", inplace=True)

    return df


if __name__ == "__main__":
    # ✅ Get the correct file path
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    processed_data_path = os.path.join(base_dir, "data", "processed_data.csv")
    raw_data_path = os.path.join(base_dir, "data", "raw_data.csv")
    output_path = os.path.join(base_dir, "data", "processed_data_with_features.csv")

    # ✅ Ensure the processed file exists
    if not os.path.exists(processed_data_path):
        raise FileNotFoundError(f"Error: {processed_data_path} not found. Run `utils/data_preprocessing.py` first.")

    # ✅ Load and process data
    df = pd.read_csv(processed_data_path)

    # ✅ If 'timestamp' is missing, reload from `raw_data.csv`
    if "timestamp" not in df.columns:
        print("⚠️ Warning: 'timestamp' missing in processed data! Trying to reload from raw data...")
        if os.path.exists(raw_data_path):
            df_raw = pd.read_csv(raw_data_path)
            if "timestamp" in df_raw.columns:
                df["timestamp"] = df_raw["timestamp"]
                print("✅ Restored 'timestamp' column from raw data.")
            else:
                raise ValueError("❌ Error: 'timestamp' column is missing from both processed and raw datasets!")
        else:
            raise ValueError("❌ Error: Neither processed nor raw data contains 'timestamp' column!")

    df = add_temporal_features(df)

    # ✅ Save the fixed dataset
    df.to_csv(output_path, index=False)
    print(f"✅ Temporal features added successfully! Saved to {output_path}")
