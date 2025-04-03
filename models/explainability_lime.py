import lime
import lime.lime_tabular
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib


class LIMEExplainer:
    def __init__(self, model, scaler, feature_names):
        """
        Initialize a LIME explainer for anomaly detection models.

        Parameters:
        - model: Trained autoencoder or LSTM model
        - scaler: Fitted scaler used to normalize data
        - feature_names: List of feature names
        """
        self.model = model
        self.scaler = scaler
        self.feature_names = feature_names

        # Generate representative training data
        # Using actual training data would be better than random data
        sample_data = self.scaler.transform(np.random.rand(100, len(feature_names)))

        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=sample_data,
            feature_names=feature_names,
            # For anomaly detection, we should use regression mode to explain reconstruction error
            mode="regression",
            # Enable continuous feature discretization
            discretize_continuous=True
        )

    def _get_reconstruction_error(self, data):
        """
        Define how reconstruction error is calculated from model prediction.

        Parameters:
        - data: Scaled input features

        Returns:
        - Reconstruction error for each instance
        """
        reconstructions = self.model.predict(data)
        mse = np.mean(np.square(data - reconstructions), axis=1)
        return mse

    def explain_instance(self, raw_instance, num_features=10):
        """
        Explain a single anomaly instance using LIME.

        Parameters:
        - raw_instance: pd.Series or np.array of unscaled features
        - num_features: Number of top features to include in explanation

        Returns:
        - LIME explanation object
        """
        # Handle different input types
        if isinstance(raw_instance, pd.Series):
            raw_instance = raw_instance.values.reshape(1, -1)
        elif isinstance(raw_instance, np.ndarray) and raw_instance.ndim == 1:
            raw_instance = raw_instance.reshape(1, -1)

        # Scale the instance
        scaled_instance = self.scaler.transform(raw_instance)

        # Function to predict reconstruction error
        # LIME requires a function that takes raw features and returns predictions
        def predict_fn(x):
            return self._get_reconstruction_error(x)

        # Generate explanation
        explanation = self.explainer.explain_instance(
            data_row=scaled_instance[0],
            predict_fn=predict_fn,
            num_features=num_features
        )

        return explanation

    def explain_anomalies(self, data_df, anomaly_indices, num_features=5):
        """
        Generate explanations for multiple anomalies.

        Parameters:
        - data_df: DataFrame containing the feature data
        - anomaly_indices: List of indices of anomalous instances
        - num_features: Number of features to include in each explanation

        Returns:
        - Dictionary of index -> explanation mapping
        """
        explanations = {}

        for idx in anomaly_indices:
            instance = data_df.iloc[idx]
            explanation = self.explain_instance(instance, num_features)
            explanations[idx] = explanation

        return explanations