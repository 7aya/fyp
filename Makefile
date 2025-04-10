# Set Python interpreter
PYTHON := python

# .PHONY ensures these are always executed
.PHONY: stream dashboard evaluate test requirements clean

# Stream real-time data (Alpaca or fallback)
stream:
	$(PYTHON) scripts/stream_data.py

# Launch Streamlit dashboard
dashboard:
	streamlit run visualization/live_dashboard.py

# Evaluate models (Dense vs LSTM vs Ensemble)
evaluate:
	$(PYTHON) scripts/evaluate_models.py

# Run synthetic anomaly test and generate SHAP-LIME reports
test:
	$(PYTHON) tests/test_with_synthetic_data.py

# Install required dependencies
requirements:
	pip install -r requirements.txt

# Clean up log files and temporary data
clean:
	rm -f logs/live_anomalies.csv
	rm -rf logs/explanations/
	rm -f data/model_scores.csv
	rm -f data/explanation_metrics.csv
	echo "Cleaned logs and evaluation artifacts"
