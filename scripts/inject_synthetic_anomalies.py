import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
input_path = os.path.join(BASE_DIR, "data", "sample_clean_data.csv")
output_path = os.path.join(BASE_DIR, "data", "sample_with_anomalies.csv")

# Load clean data
df = pd.read_csv(input_path)

# Add 'is_anomaly' column (default: 0)
df["is_anomaly"] = 0

# Inject N anomalies
N = 10
anomaly_indices = np.random.choice(df.index, size=N, replace=False)

for idx in anomaly_indices:
    anomaly_type = np.random.choice(["spike", "drop", "volume_surge", "flatline"])

    if anomaly_type == "spike":
        df.loc[idx, "Close"] *= 1.3
        df.loc[idx, "High"] *= 1.3
        df.loc[idx, "Low"] *= 1.2

    elif anomaly_type == "drop":
        df.loc[idx, "Close"] *= 0.7
        df.loc[idx, "Low"] *= 0.6
        df.loc[idx, "High"] *= 0.75

    elif anomaly_type == "volume_surge":
        df.loc[idx, "Volume"] *= 10

    elif anomaly_type == "flatline":
        price = df.loc[idx, "Close"]
        df.loc[idx, ["Open", "High", "Low", "Close"]] = price
        df.loc[idx, "Volume"] = 1  # unrealistic flatline volume

    # Mark as anomaly
    df.loc[idx, "is_anomaly"] = 1

# Save new dataset
df.to_csv(output_path, index=False)
print(f"✅ Injected {N} synthetic anomalies and saved to {output_path}")
