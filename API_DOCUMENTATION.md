# Telecom Churn Prediction API Documentation

## Overview
AI-powered REST API for predicting customer churn using XGBoost machine learning model.

**Base URL:** `http://localhost:5000`
**Model Performance:** 93.6% Accuracy, 89.5% ROC-AUC

## Quick Start

### 1. Installation
```bash
# Clone or download the project
cd telecom-churn-prediction

# Install dependencies
pip install -r requirements.txt

# Run the API
python churn_prediction_backend.py
```

### 2. Docker Deployment
```bash
# Build and run with Docker Compose
docker-compose up -d

# Or build manually
docker build -t churn-api .
docker run -p 5000:5000 churn-api
```

## API Endpoints

### 1. Home - GET `/`
Get API information and available endpoints.

**Response:**
```json
{
  "message": "🚀 Telecom Churn Prediction API",
  "version": "1.0",
  "status": "active",
  "developer": "GauravPatil2515",
  "demo_mode": false,
  "model_performance": {
    "accuracy": 0.936,
    "roc_auc": 0.895,
    "precision": 0.797,
    "recall": 0.756,
    "f1_score": 0.776
  },
  "endpoints": { ... }
}
```

### 2. Health Check - GET `/health`
Check if the API is running and healthy.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2025-08-04T18:13:32Z",
  "model_loaded": true,
  "service": "Telecom Churn Prediction API"
}
```

### 3. Model Information - GET `/model_info`
Get detailed information about the model.

**Response:**
```json
{
  "model_type": "XGBoost Classifier",
  "feature_count": 34,
  "training_features": ["Account length", "Customer service calls", ...],
  "performance_metrics": {
    "accuracy": 0.936,
    "roc_auc": 0.895,
    "precision": 0.797,
    "recall": 0.756,
    "f1_score": 0.776
  },
  "training_date": "2025-08-04 18:13:32",
  "demo_mode": false,
  "note": "Production model active"
}
```

### 4. Sample Data - GET `/sample`
Get sample input data for testing.

**Response:**
```json
{
  "sample_input": {
    "account_length": 128,
    "customer_service_calls": 1,
    "total_day_minutes": 265.1,
    ...
  },
  "usage": "POST this data to /predict endpoint",
  "note": "Modify values as needed for testing"
}
```

### 5. Single Prediction - POST `/predict`
Predict churn for a single customer.

**Request Body:**
```json
{
  "account_length": 128,
  "customer_service_calls": 1,
  "total_day_minutes": 265.1,
  "total_day_calls": 110,
  "total_day_charge": 45.07,
  "total_eve_minutes": 197.4,
  "total_eve_calls": 99,
  "total_eve_charge": 16.78,
  "total_night_minutes": 244.7,
  "total_night_calls": 91,
  "total_night_charge": 11.01,
  "total_intl_minutes": 10.0,
  "total_intl_calls": 3,
  "total_intl_charge": 2.70,
  "number_vmail_messages": 0,
  "international_plan": "No",
  "voice_mail_plan": "No"
}
```

**Response:**
```json
{
  "churn_probability": 0.1234,
  "churn_prediction": 0,
  "risk_level": "Low",
  "risk_color": "#28a745",
  "recommendations": [
    "✅ Customer appears stable",
    "📈 Consider upselling opportunities",
    "📧 Promote voice mail plan adoption"
  ],
  "prediction_timestamp": "2025-08-04T18:13:32Z",
  "model_note": "Production model prediction",
  "input_data": { ... },
  "status": "success"
}
```

### 6. Batch Predictions - POST `/predict_batch`
Predict churn for multiple customers.

**Request Body:**
```json
[
  { /* customer 1 data */ },
  { /* customer 2 data */ },
  { /* ... */ }
]
```

**Response:**
```json
{
  "predictions": [
    {
      "customer_index": 0,
      "churn_probability": 0.1234,
      "churn_prediction": 0,
      "risk_level": "Low",
      ...
    },
    ...
  ],
  "total_customers": 5,
  "successful_predictions": 5,
  "status": "success"
}
```

## Risk Levels
- **Low Risk** (< 30%): 🟢 Green - Stable customer
- **Medium Risk** (30-70%): 🟡 Yellow - Monitor closely  
- **High Risk** (> 70%): 🔴 Red - Immediate action required

## Error Handling
All endpoints return appropriate HTTP status codes:
- `200`: Success
- `400`: Bad Request (missing/invalid data)
- `500`: Internal Server Error

**Error Response Format:**
```json
{
  "error": "Error description",
  "message": "Detailed error message",
  "status": "error",
  "missing_fields": ["field1", "field2"]  // For validation errors
}
```

## Testing Examples

### cURL Examples
```bash
# Health check
curl http://localhost:5000/health

# Get sample data
curl http://localhost:5000/sample

# Make prediction
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{
       "account_length": 128,
       "customer_service_calls": 1,
       "total_day_minutes": 265.1,
       "total_day_calls": 110,
       "total_day_charge": 45.07,
       "total_eve_minutes": 197.4,
       "total_eve_calls": 99,
       "total_eve_charge": 16.78,
       "total_night_minutes": 244.7,
       "total_night_calls": 91,
       "total_night_charge": 11.01,
       "total_intl_minutes": 10.0,
       "total_intl_calls": 3,
       "total_intl_charge": 2.70,
       "number_vmail_messages": 0,
       "international_plan": "No",
       "voice_mail_plan": "No"
     }'
```

### Python Example
```python
import requests
import json

# API endpoint
url = "http://localhost:5000/predict"

# Sample customer data
customer_data = {
    "account_length": 128,
    "customer_service_calls": 1,
    "total_day_minutes": 265.1,
    "total_day_calls": 110,
    "total_day_charge": 45.07,
    "total_eve_minutes": 197.4,
    "total_eve_calls": 99,
    "total_eve_charge": 16.78,
    "total_night_minutes": 244.7,
    "total_night_calls": 91,
    "total_night_charge": 11.01,
    "total_intl_minutes": 10.0,
    "total_intl_calls": 3,
    "total_intl_charge": 2.70,
    "number_vmail_messages": 0,
    "international_plan": "No",
    "voice_mail_plan": "No"
}

# Make prediction
response = requests.post(url, json=customer_data)
result = response.json()

print(f"Churn Probability: {result['churn_probability']:.1%}")
print(f"Risk Level: {result['risk_level']}")
print("Recommendations:")
for rec in result['recommendations']:
    print(f"  - {rec}")
```

## Model Features
The model uses 34 engineered features including:
- **Basic Features:** Account length, service calls, usage minutes/calls/charges
- **Engineered Features:** Total usage, charge ratios, usage patterns
- **Categorical Features:** International plan, voice mail plan (encoded)
- **Interaction Features:** High-value customer indicators, usage intensity

## Deployment Options

### 1. Local Development
```bash
python churn_prediction_backend.py
```

### 2. Docker
```bash
docker-compose up -d
```

### 3. Production Deployment
- Use gunicorn for production WSGI server
- Add reverse proxy (nginx) for load balancing
- Implement authentication and rate limiting
- Add monitoring and logging
- Use HTTPS in production

## Model Training
To use the production model instead of demo mode:
1. Run the Jupyter notebook to train the XGBoost model
2. Ensure model files are saved in `models/` directory:
   - `xgboost_churn_model.pkl`
   - `feature_scaler.pkl` 
   - `model_metadata.json`
3. Restart the API - it will automatically load the production model

## Support
- **Developer:** GauravPatil2515
- **Technology Stack:** XGBoost, Flask, Docker, Streamlit
- **Model Type:** XGBoost Classifier with SHAP explainability
