"""
Hybrid SHAP-LIME Explainer for Financial Anomaly Detection.

This module provides methods to generate hybrid explanations combining
SHAP (SHapley Additive exPlanations) and LIME (Local Interpretable Model-agnostic Explanations)
for interpreting anomaly detection results in financial time series data.
"""

import numpy as np
import pandas as pd
import shap
import os
import sys
import traceback
import logging
import tensorflow as tf

# Setup logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Try to import LIME with fallback
try:
    from lime import lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    logger.warning("LIME not available. Will use simplified explanations.")
    LIME_AVAILABLE = False




def prepare_visualization_data(hybrid_dict, feature_cols, min_visible_value=0.05):
        """
        Convert hybrid explanation dictionary into DataFrames for visualization.

        Returns:
            shap_df, lime_df, combined_df
        """
        shap_values = []
        lime_values = []
        combined_values = []

        for feat in feature_cols:
            data = hybrid_dict.get(feat, {"shap": 0.0, "lime": 0.0, "combined": 0.0})
            shap_values.append({"Feature": feat, "Contribution": data.get("shap", 0.0)})
            lime_values.append({"Feature": feat, "Contribution": data.get("lime", 0.0)})
            combined_values.append({"Feature": feat, "Contribution": data.get("combined", 0.0)})

        shap_df = pd.DataFrame(shap_values)
        lime_df = pd.DataFrame(lime_values)
        combined_df = pd.DataFrame(combined_values)

        # Filter out very small contributions to improve clarity
        shap_df = shap_df[shap_df["Contribution"].abs() >= min_visible_value]
        lime_df = lime_df[lime_df["Contribution"].abs() >= min_visible_value]
        combined_df = combined_df[combined_df["Contribution"].abs() >= min_visible_value]

        shap_df = shap_df.sort_values(by="Contribution", key=lambda x: x.abs(), ascending=False)
        lime_df = lime_df.sort_values(by="Contribution", key=lambda x: x.abs(), ascending=False)
        combined_df = combined_df.sort_values(by="Contribution", key=lambda x: x.abs(), ascending=False)

        return shap_df, lime_df, combined_df


def create_prediction_function(model, scaler, expected_timesteps=None):
    """
    Create a prediction function for the anomaly detection model.

    If the model expects 3D input (e.g., (None, timesteps, features)) and
    a 2D input is provided, this function replicates the input to match the expected shape.

    Parameters:
        model : tf.keras.Model
            The trained autoencoder model.
        scaler : StandardScaler
            The scaler used to preprocess data.
        expected_timesteps : int or None, optional
            The number of timesteps to replicate for 2D inputs.

    Returns:
        function: A prediction function that takes raw input data and returns anomaly scores.
    """
    def predict_fn(x):
        try:
            exp_shape = model.input_shape  # e.g., (None, 10, 5) or (None, 5)
            if len(exp_shape) == 3:
                ts = expected_timesteps if expected_timesteps is not None else exp_shape[1]
                if x.ndim == 2:
                    x = np.tile(x[:, np.newaxis, :], (1, ts, 1))
            original_shape = x.shape
            if x.ndim == 3:
                batch_size, timesteps, n_features = x.shape
                flat_x = x.reshape(-1, n_features)
                scaled_flat_x = scaler.transform(flat_x)
                x_scaled = scaled_flat_x.reshape(batch_size, timesteps, n_features)
            else:
                x_scaled = scaler.transform(x)
            reconstructions = model.predict(x_scaled, verbose=0)
            if len(exp_shape) == 3:
                mse = np.mean(np.square(x_scaled - reconstructions), axis=(1, 2))
            else:
                mse = np.mean(np.square(x_scaled - reconstructions), axis=1)
            return mse
        except Exception as e:
            logger.error(f"Error in predict_fn: {str(e)}")
            logger.error(traceback.format_exc())
            return np.ones(x.shape[0]) * 0.1
    return predict_fn


def _prepare_input(input_vector, expected_timesteps, model):
    """
    Prepare the input vector.

    If the model expects 3D input and expected_timesteps is provided,
    replicate the 2D input to form a sequence of shape (1, expected_timesteps, n_features).
    If the input is provided as a DataFrame, convert it to a NumPy array first.

    Returns:
        NumPy array with appropriate shape.
    """
    if isinstance(input_vector, pd.Series):
        arr = input_vector.values.reshape(1, -1)
    elif isinstance(input_vector, pd.DataFrame):
        arr = input_vector.values
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim == 2 and arr.shape[0] != 1:
            arr = arr.reshape(1, *arr.shape)
    else:
        arr = np.array(input_vector)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
    if len(model.input_shape) == 3:
        ts = expected_timesteps if expected_timesteps is not None else model.input_shape[1]
        if arr.ndim == 2:
            arr = np.tile(arr[:, np.newaxis, :], (1, ts, 1))
    return arr


def generate_shap_values(model, scaler, input_vector, feature_names, num_samples=100, expected_timesteps=None):
    """
    Generate SHAP values for explaining an anomaly.

    Parameters:
        model: tf.keras.Model
            The trained autoencoder model.
        scaler: StandardScaler
            The scaler used for preprocessing.
        input_vector: pd.Series or np.ndarray
            Feature values for the instance to explain.
        feature_names: list
            List of feature names.
        num_samples: int, optional
            Number of background samples to generate.
        expected_timesteps: int or None, optional
            For 3D models, the number of timesteps.

    Returns:
        shap_dict: dict
            Dictionary of SHAP values per feature.
        anomaly_score: float
            The anomaly score (MSE).
    """
    try:
        input_array = _prepare_input(input_vector, expected_timesteps, model)
        predict_fn = create_prediction_function(model, scaler, expected_timesteps)
        # For explanation, use a representative vector:
        if input_array.ndim == 3:
            representative = input_array[0, 0, :].reshape(1, -1)
        else:
            representative = input_array
        std_values = np.maximum(np.abs(representative[0]) * 0.1, 0.01)
        background_data = np.zeros((num_samples, len(feature_names)))
        for i in range(len(feature_names)):
            background_data[:, i] = np.random.normal(representative[0, i] if representative.ndim==2 else representative[0, i],
                                                      std_values[i], num_samples)
        explainer = shap.KernelExplainer(predict_fn, background_data)
        shap_values = explainer.shap_values(representative, nsamples=100)
        anomaly_score = float(predict_fn(input_array)[0])
        if representative.ndim == 2:
            shap_vals = shap_values[0]
        else:
            shap_vals = shap_values[0][0]
        shap_dict = {feature: float(shap_vals[i]) for i, feature in enumerate(feature_names)}
        return shap_dict, anomaly_score
    except Exception as e:
        logger.error(f"Error generating SHAP values: {str(e)}")
        logger.error(traceback.format_exc())
        empty_dict = {feature: 0.0 for feature in feature_names}
        return empty_dict, 0.0


def generate_lime_values(model, scaler, input_vector, feature_names, num_samples=5000, expected_timesteps=None):
    """
    Generate LIME explanations for an anomaly.

    Parameters:
        model: tf.keras.Model
            The trained autoencoder model.
        scaler: StandardScaler
            The scaler used for preprocessing.
        input_vector: pd.Series or np.ndarray
            Feature values for the instance to explain.
        feature_names: list
            List of feature names.
        num_samples: int, optional
            Number of samples for LIME explanation.
        expected_timesteps: int or None, optional
            For 3D models, the number of timesteps.

    Returns:
        lime_dict: dict
            Dictionary of LIME values per feature.
    """
    if not LIME_AVAILABLE:
        return {feature: 0.0 for feature in feature_names}
    try:
        input_array = _prepare_input(input_vector, expected_timesteps, model)
        predict_fn = create_prediction_function(model, scaler, expected_timesteps)
        if input_array.ndim == 3:
            representative = input_array[0, 0, :].reshape(1, -1)
        else:
            representative = input_array
        std_values = np.maximum(np.abs(representative[0]) * 0.1, 0.01)
        background_data = np.zeros((num_samples, len(feature_names)))
        for i in range(len(feature_names)):
            background_data[:, i] = np.random.normal(representative[0, i] if representative.ndim==2 else representative[0, i],
                                                      std_values[i], num_samples)
        lime_explainer = lime_tabular.LimeTabularExplainer(
            background_data,
            feature_names=feature_names,
            mode="regression",
            discretize_continuous=False
        )
        lime_exp = lime_explainer.explain_instance(
            representative[0],
            predict_fn,
            num_features=len(feature_names),
            num_samples=num_samples
        )
        lime_explanation = lime_exp.as_list()
        lime_dict = {}
        for feature, weight in lime_explanation:
            for feat_name in feature_names:
                if feat_name.lower() in feature.lower():
                    lime_dict[feat_name] = float(weight)
                    break
        for feature in feature_names:
            if feature not in lime_dict:
                lime_dict[feature] = 0.0
        return lime_dict
    except Exception as e:
        logger.error(f"Error generating LIME values: {str(e)}")
        logger.error(traceback.format_exc())
        return {feature: 0.0 for feature in feature_names}


def combine_explanations(shap_dict, lime_dict, feature_names, combine_method="weighted_average"):
    """
    Combine SHAP and LIME explanations.

    Parameters:
        shap_dict: dict
            Dictionary with SHAP values.
        lime_dict: dict
            Dictionary with LIME values.
        feature_names: list
            List of feature names.
        combine_method: str, optional
            Method to combine explanations ("weighted_average", "max_abs", or "average").

    Returns:
        combined_dict: dict
            Dictionary with combined explanation values.
    """
    for feature in feature_names:
        if feature not in shap_dict:
            shap_dict[feature] = 0.0
        if feature not in lime_dict:
            lime_dict[feature] = 0.0
    if combine_method == "weighted_average":
        combined_dict = {feature: 0.7 * shap_dict[feature] + 0.3 * lime_dict[feature] for feature in feature_names}
    elif combine_method == "max_abs":
        combined_dict = {feature: shap_dict[feature] if abs(shap_dict[feature]) > abs(lime_dict[feature]) else lime_dict[feature] for feature in feature_names}
    else:
        combined_dict = {feature: (shap_dict[feature] + lime_dict[feature]) / 2 for feature in feature_names}
    return combined_dict


def generate_shap_lime_hybrid(model, scaler, input_vector, feature_names, combine_method="weighted_average", expected_timesteps=None):
    """
    Generate hybrid explanations combining SHAP and LIME.

    Parameters:
        model: tf.keras.Model
            The trained autoencoder model.
        scaler: StandardScaler
            The scaler used for preprocessing.
        input_vector: pd.Series, DataFrame, or np.ndarray
            Feature values for the instance to explain.
        feature_names: list
            List of feature names.
        combine_method: str, optional
            Method to combine explanations.
        expected_timesteps: int or None, optional
            For models expecting 3D input, the number of timesteps (e.g., 10).

    Returns:
        result: dict
            Dictionary with combined explanations and metadata.
    """
    try:
        shap_dict, anomaly_score = generate_shap_values(
            model, scaler, input_vector, feature_names, expected_timesteps=expected_timesteps
        )

        lime_dict = generate_lime_values(
            model, scaler, input_vector, feature_names, expected_timesteps=expected_timesteps
        )

        combined_dict = combine_explanations(shap_dict, lime_dict, feature_names, combine_method)
        result = {
            "_meta": {
                "prediction": anomaly_score,
                "combine_method": combine_method
            }
        }
        for feature in feature_names:
            result[feature] = {
                "shap": shap_dict.get(feature, 0.0),
                "lime": lime_dict.get(feature, 0.0),
                "combined": combined_dict.get(feature, 0.0)
            }
        return result
    except Exception as e:
        logger.error(f"Error generating hybrid explanation: {str(e)}")
        logger.error(traceback.format_exc())
        error_result = {
            "_meta": {
                "prediction": 0.0,
                "error": str(e),
                "combine_method": combine_method
            }
        }
        for feature in feature_names:
            error_result[feature] = {"shap": 0.0, "lime": 0.0, "combined": 0.0}
        return error_result


def _test():
    """Test the explainer with dummy data for both 2D and 3D models."""
    try:
        from sklearn.preprocessing import StandardScaler
        # 2D model test (Dense autoencoder)
        input_dim = 5
        test_model_2d = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(3, activation='relu'),
            tf.keras.layers.Dense(input_dim, activation='sigmoid')
        ])
        test_model_2d.compile(optimizer='adam', loss='mse')

        # 3D model test (LSTM autoencoder)
        timesteps = 10
        test_model_3d = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(timesteps, input_dim)),
            tf.keras.layers.LSTM(8, return_sequences=True),
            tf.keras.layers.LSTM(4, return_sequences=False),
            tf.keras.layers.RepeatVector(timesteps),
            tf.keras.layers.LSTM(4, return_sequences=True),
            tf.keras.layers.LSTM(8, return_sequences=True),
            tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(input_dim))
        ])
        test_model_3d.compile(optimizer='adam', loss='mse')

        # Dummy scaler for 5 features
        test_scaler = StandardScaler()
        test_scaler.mean_ = np.zeros(input_dim)
        test_scaler.scale_ = np.ones(input_dim)
        test_scaler.feature_names_in_ = np.array(['Open', 'High', 'Low', 'Close', 'Volume'])

        feature_names = ['Open', 'High', 'Low', 'Close', 'Volume']
        input_vector = pd.Series([100.0, 105.0, 95.0, 102.0, 1000000], index=feature_names)

        # Test with 2D model
        print("Testing with 2D model...")
        result_2d = generate_shap_lime_hybrid(test_model_2d, test_scaler, input_vector, feature_names)
        print("2D model test successful!")
        print(result_2d)

        # For 3D model, simulate an input as a DataFrame with shape (10, 5)
        sequence = np.tile(input_vector.values, (timesteps, 1))  # shape (10, 5)
        sequence_df = pd.DataFrame(sequence, columns=feature_names)

        print("\nTesting with 3D model...")
        result_3d = generate_shap_lime_hybrid(test_model_3d, test_scaler, sequence_df, feature_names, expected_timesteps=timesteps)
        print("3D model test successful!")
        print(result_3d)

        return True
    except Exception as e:
        print(f"Test failed: {str(e)}")
        print(traceback.format_exc())
        return False

__all__ = ["generate_shap_lime_hybrid", "prepare_visualization_data"]

if __name__ == "__main__":
    _test()
