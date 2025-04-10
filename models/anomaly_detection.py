import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.regularizers import l1_l2
from sklearn.preprocessing import StandardScaler
import joblib
import os


def load_data():
    """
    Loads preprocessed financial data from the designated `data/` directory. Ensures the necessary scaler and CSV file
    exist and applies scaling to the specified feature columns.

    :return:
    - DataFrame: The raw financial data with timestamps.
    - numpy.ndarray: Scaled feature matrix, suitable for model consumption.
    """

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    file_path = os.path.join(base_dir, "data", "processed_data_with_features.csv")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Error: {file_path} not found. Run `utils/data_preprocessing.py` first.")

    df = pd.read_csv(file_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)

    feature_cols = ["Open", "High", "Low", "Close", "Volume"]
    df_filtered = df[feature_cols]

    scaler = joblib.load(os.path.join(base_dir, "models", "scaler.pkl"))
    data_scaled = scaler.transform(df_filtered)

    return df, data_scaled


def build_autoencoder(input_dim):
    """
    Constructs an Autoencoder neural network architecture with L1-L2 regularisation and dropout layers to
    prevent overfitting. The model includes an encoder, bottleneck, and decoder with ReLU activation.

    :param input_dim: Integer, representing the number of input features.
    :return:
    keras.Model: A compiled Autoencoder model optimised using the Adam optimiser.
    """

    input_layer = tf.keras.layers.Input(shape=(input_dim,))

    # Encoder
    encoded = Dense(64, activation='relu', activity_regularizer=l1_l2(1e-5, 1e-4))(input_layer)
    encoded = Dropout(0.2)(encoded)
    encoded = Dense(32, activation='relu')(encoded)

    # Bottleneck
    bottleneck = Dense(16, activation='relu')(encoded)

    # Decoder
    decoded = Dense(32, activation='relu')(bottleneck)
    decoded = Dropout(0.2)(decoded)
    decoded = Dense(64, activation='relu')(decoded)
    output = Dense(input_dim, activation='sigmoid')(decoded)

    autoencoder = tf.keras.models.Model(inputs=input_layer, outputs=output)
    autoencoder.compile(optimizer='adam', loss='mean_squared_error')

    return autoencoder


def detect_anomalies(autoencoder, data, threshold=None):
    """
    Identifies anomalies in the provided dataset based on reconstruction error (Mean Squared Error, MSE)
    computed by the trained Autoencoder.

    :param autoencoder: keras.Model, a pre-trained Autoencoder for reconstruction.
    :param data: numpy.ndarray, scaled input features to evaluate.
    :param threshold: Optional float, a custom threshold for anomaly classification. If None,
    the 95th percentile of the MSE distribution is used.
    :return:
    - numpy.ndarray: Binary array indicating anomalous (1) or normal (0) instances.
    - numpy.ndarray: Array of reconstruction error values (MSE) for each instance.
    """

    reconstructions = autoencoder.predict(data, verbose=0)
    mse = np.mean(np.square(data - reconstructions), axis=1)

    # Dynamically set the anomaly threshold as the 95th percentile of reconstruction errors.
    if threshold is None:
        threshold = np.percentile(mse, 95)

    anomalies = mse > threshold
    return anomalies.astype(int), mse


if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    model_path = os.path.join(base_dir, "models", "autoencoder.h5")

    #  Load or rebuild model
    if os.path.exists(model_path):
        autoencoder = tf.keras.models.load_model(model_path)
        print(f"Loaded existing model from {model_path}")
    else:
        print("Model not found, building new autoencoder...")
        _, data_scaled = load_data()
        autoencoder = build_autoencoder(input_dim=data_scaled.shape[1])
        autoencoder.fit(data_scaled, data_scaled, epochs=50, batch_size=256, validation_split=0.2, verbose=1)
        autoencoder.save(model_path)
        print(f"New model trained and saved to {model_path}")

    # Load data and run detection
    df, data_scaled = load_data()
    df["Anomaly"], mse = detect_anomalies(autoencoder, data_scaled)

    # Save results
    output_path = os.path.join(base_dir, "data", "processed_data_with_features.csv")
    df.to_csv(output_path, index=False)
    print(f"Anomaly detection complete! Results saved to {output_path}")
