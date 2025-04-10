import unittest
import numpy as np
from models.anomaly_detection import detect_anomalies
import tensorflow as tf
import joblib


class TestAnomalyDetection(unittest.TestCase):
    def test_anomaly_detection_output(self):
        #  Load autoencoder model for proper function call
        autoencoder = tf.keras.models.load_model("../models/autoencoder.h5")
        test_data = np.random.rand(100, 5)  # Simulated test data

        #  Correct function call with model & data
        anomalies, mse = detect_anomalies(autoencoder, test_data, threshold=0.01)
        # Ensure correct output shape
        self.assertEqual(len(anomalies), 100)


if __name__ == "__main__":
    unittest.main()
