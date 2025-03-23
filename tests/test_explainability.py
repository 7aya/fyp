import unittest
import numpy as np
from models.explainability import load_model_and_data, explain_with_shap

class TestExplainability(unittest.TestCase):
    def test_shap_explanation(self):
        autoencoder, scaler, original_data, data_scaled = load_model_and_data()

        # ✅ Print debugging information
        print(f"✅ Autoencoder input shape: {data_scaled.shape}")
        print(f"✅ Original data shape: {original_data.shape}")

        try:
            explain_with_shap(autoencoder, data_scaled, original_data, scaler)  # ✅ Pass scaler here
            success = True
        except Exception as e:
            print(f"❌ SHAP explainability failed: {e}")
            success = False

        self.assertTrue(success, "SHAP explainability failed")

if __name__ == "__main__":
    unittest.main()
