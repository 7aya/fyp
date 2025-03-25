import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import joblib

# === ✅ Paths
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
data_path = os.path.join(base_dir, "data", "processed_data_with_features.csv")
model_path = os.path.join(base_dir, "models", "lstm_autoencoder.h5")
scaler_path = os.path.join(base_dir, "models", "scaler_lstm.pkl")

# === ✅ Load data
df = pd.read_csv(data_path)
features = ["Open", "High", "Low", "Close", "Volume"]
data = df[features].copy()

# === ✅ Scale
scaler = StandardScaler()
data_scaled = scaler.fit_transform(data)

# === ✅ Create sequences
TIME_STEPS = 10
def create_sequences(data, time_steps=TIME_STEPS):
    return np.array([data[i:i + time_steps] for i in range(len(data) - time_steps)])

X_seq = create_sequences(data_scaled)

# === ✅ Build model
model = tf.keras.models.Sequential([
    tf.keras.layers.LSTM(64, input_shape=(X_seq.shape[1], X_seq.shape[2]), return_sequences=True),
    tf.keras.layers.LSTM(32, return_sequences=False),
    tf.keras.layers.RepeatVector(X_seq.shape[1]),
    tf.keras.layers.LSTM(32, return_sequences=True),
    tf.keras.layers.LSTM(64, return_sequences=True),
    tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(X_seq.shape[2]))
])

model.compile(optimizer="adam", loss="mse")
model.summary()

# === ✅ Train
history = model.fit(X_seq, X_seq, epochs=20, batch_size=32, validation_split=0.1, shuffle=False)

# === ✅ Save
model.save(model_path)
joblib.dump(scaler, scaler_path)

print(f"✅ LSTM model saved to {model_path}")
print(f"✅ Scaler saved to {scaler_path}")
