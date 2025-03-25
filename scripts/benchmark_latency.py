import time
import requests

# Choose the deployed API URL or local (switch as needed)
BASE_URL = "https://web-production-fefc.up.railway.app"

# Endpoints to test
endpoints = ["/", "/anomalies", "/anomaly-summary"]

print("📊 Latency Benchmarking:\n")
for endpoint in endpoints:
    url = f"{BASE_URL}{endpoint}"
    try:
        start = time.time()
        response = requests.get(url)
        duration = (time.time() - start) * 1000  # in milliseconds
        print(f"✅ {endpoint} | Status: {response.status_code} | Time: {duration:.2f} ms")
    except Exception as e:
        print(f"❌ {endpoint} | Error: {str(e)}")
