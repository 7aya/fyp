from flask import Flask, jsonify, request
import pandas as pd
import os
from fastapi import FastAPI
from fastapi.responses import JSONResponse

app = FastAPI()

@app.get("/")
def root():
    return {"message": "🚀 Financial Anomaly Detection API is live!"}


app = Flask(__name__)


def load_anomalies():
    """
    Load anomaly data from processed dataset.
    Returns DataFrame if data exists, otherwise returns None.
    """
    data_path = os.path.join("data", "processed_data_with_features.csv")
    if not os.path.exists(data_path):
        return None  # ✅ Fix: Return None instead of a tuple

    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)

    if 'Anomaly' not in df.columns:
        return None  # ✅ Fix: Return None instead of a tuple

    return df[df['Anomaly'] == 1]  # ✅ Returns a DataFrame


@app.route("/anomalies", methods=["GET"])
def get_anomalies():
    """
    API endpoint to fetch anomalies.
    Use optional `limit` query param to fetch recent anomalies.
    """
    anomalies = load_anomalies()

    if anomalies is None or anomalies.empty:  # ✅ Fix: Handle missing anomalies properly
        return jsonify({"error": "No anomalies found."}), 404

    # ✅ Allow fetching only the most recent `n` anomalies
    limit = request.args.get("limit", default=None, type=int)
    if limit:
        anomalies = anomalies.sort_values(by="timestamp", ascending=False).head(limit)

    return jsonify(anomalies.to_dict(orient="records"))  # ✅ Now this will always be a DataFrame!


@app.route("/anomaly-summary", methods=["GET"])
def anomaly_summary():
    """
    API endpoint to get summary of detected anomalies.
    """
    anomalies = load_anomalies()

    if anomalies is None or anomalies.empty:
        return jsonify({"total_anomalies": 0, "latest_anomaly": "None"}), 404

    total_anomalies = len(anomalies)
    latest_anomaly = anomalies["timestamp"].max() if total_anomalies > 0 else "None"

    return jsonify({
        "total_anomalies": total_anomalies,
        "latest_anomaly": str(latest_anomaly)
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=True)
