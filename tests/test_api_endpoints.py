import requests

BASE_URL = "https://web-production-fefc.up.railway.app"

def test_root_endpoint():
    res = requests.get(f"{BASE_URL}/")
    assert res.status_code == 200
    assert "message" in res.json()

def test_anomalies_endpoint():
    res = requests.get(f"{BASE_URL}/anomalies")
    assert res.status_code in [200, 404]

def test_summary_endpoint():
    res = requests.get(f"{BASE_URL}/anomaly-summary")
    assert res.status_code in [200, 404]
