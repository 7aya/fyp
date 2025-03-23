# **User Guide: Financial Anomaly Detection System**  
## **1. Introduction**  
This guide explains how to use the **Financial Anomaly Detection System**, which identifies unusual activity in stock market data.

## **2. System Requirements**  
### **📌 Prerequisites:**  
- **Python 3.8+**  
- **Virtual Environment Activated (`.venv`)**  
- Install dependencies:  
  ```sh
  pip install -r requirements.txt
  ```

## **3. Running the System**  
### **🚀 Step 1: Preprocess Data**  
To fetch and process stock data from Yahoo Finance:  
```sh
python utils/data_preprocessing.py
```

### **🚀 Step 2: Train the Anomaly Detection Model**  
```sh
python models/anomaly_detection.py
```

### **🚀 Step 3: Run Explainability Analysis**  
```sh
python models/explainability.py
```

### **🚀 Step 4: Run API Server**  
To launch the **Flask API**, which serves anomaly data:  
```sh
python api.py
```
or with **Gunicorn** for production:  
```sh
gunicorn --bind 0.0.0.0:5050 api:app
```

### **🚀 Step 5: Run the Streamlit Dashboard**  
To view detected anomalies in a web interface:  
```sh
streamlit run visualization/dashboard.py
```
Then, open **http://localhost:8501** in a browser.

## **4. Using the API**  
### **✅ Get Anomalies**
```sh
curl -X GET http://127.0.0.1:5050/anomalies
```
#### **Example Response:**  
```json
[
  {
    "timestamp": "2025-03-13 13:30:00+00:00",
    "Close": 0.1484,
    "High": 0.1672,
    "Low": 0.1457,
    "Open": 0.1746,
    "Volume": 15.03,
    "Anomaly": 1
  }
]
```

### **5. Testing the System**  
Run all tests:  
```sh
pytest tests/
```
Run integration tests:  
```sh
python tests/test_integration.py
```
Run explainability tests:  
```sh
python tests/test_explainability.py
```

## **6. FAQs**  
### 🔹 **Why am I getting `No anomalies found` in the API?**  
- Make sure you **trained the model** using `models/anomaly_detection.py`  
- Ensure you ran `data_preprocessing.py` before training  

### 🔹 **How do I deploy this API to AWS/GCP?**  
- The system supports **deployment to AWS Lambda / EC2 / Google Cloud Run**  
- Follow cloud deployment steps in **deployment.md (Coming Soon)**  

---
### **✅ Conclusion**  
You now have a fully functional **Financial Anomaly Detection System** running locally! 🚀