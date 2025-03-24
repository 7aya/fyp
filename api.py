from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
import pandas as pd
import os

app = FastAPI()


@app.get("/")
def root():
    return {"message": "🚀 Financial Anomaly Detection API is live!"}


def load_anomalies():
    """
    Load anomaly data from processed dataset.
    """
    data_path = os.path.join("data", "processed_data_with_features.csv")
    if not os.path.exists(data_path):
        return None

    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)

    if 'Anomaly' not in df.columns:
        return None

    return df[df['Anomaly'] == 1]


@app.get("/anomalies")
def get_anomalies(limit: int = None):
    """
    Get list of detected anomalies (optionally limited).
    """
    anomalies = load_anomalies()
    if anomalies is None or anomalies.empty:
        raise HTTPException(status_code=404, detail="No anomalies found.")

    if limit:
        anomalies = anomalies.sort_values(by="timestamp", ascending=False).head(limit)

    return anomalies.to_dict(orient="records")


@app.get("/anomaly-summary")
def anomaly_summary():
    """
    Return a summary of anomaly detection.
    """
    anomalies = load_anomalies()
    if anomalies is None or anomalies.empty:
        return JSONResponse(status_code=404, content={
            "total_anomalies": 0,
            "latest_anomaly": "None"
        })

    return {
        "total_anomalies": len(anomalies),
        "latest_anomaly": str(anomalies["timestamp"].max())
    }
