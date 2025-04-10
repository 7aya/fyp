import os
import subprocess

print(" Starting Financial Anomaly Detection Pipeline")

try:
    print(" Starting real-time streaming...")
    subprocess.run(["python", "scripts/stream_data.py"], check=True)

    print(" Starting Streamlit dashboard...")
    subprocess.run(["streamlit", "run", "visualization/live_dashboard.py"], check=True)

except subprocess.CalledProcessError as e:
    print(f" Failed to run step: {e}")
