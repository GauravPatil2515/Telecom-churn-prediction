# Telecom Churn Prediction System

A comprehensive machine learning solution for predicting customer churn in the telecom industry using XGBoost algorithm with SHAP explainability.

## 📊 Model Performance
- **Accuracy**: 93.6%
- **ROC-AUC**: 89.5%
- **Precision**: 79.7%
- **Recall**: 75.6%
- **F1-Score**: 77.6%

## 🏗️ Project Structure

```
telecom-churn-prediction/
│── data/                    # Dataset storage (optional)
│── notebooks/               # Jupyter notebooks (EDA, modeling, SHAP)
│   └── XGBoost_Telecom_Churn_Prediction_System.ipynb
│── src/                     # Python source code
│   ├── churn_prediction_backend.py    # Flask API
│   ├── train_model.py                 # Model training script
│   ├── test_api.py                    # API testing
│   └── test_customer.json             # Test data
│── app/                     # Streamlit dashboard
│   └── streamlit_dashboard.py
│── reports/                 # Final reports and documentation
│   └── Final_Report.md
│── models/                  # Trained model files
│   ├── xgboost_churn_model.pkl
│   ├── feature_scaler.pkl
│   └── model_metadata.json
│── requirements.txt         # Python dependencies
│── Dockerfile              # Docker configuration
│── docker-compose.yml      # Multi-service deployment
│── nginx.conf             # Reverse proxy config
│── deploy.sh              # Linux deployment script
│── deploy.bat             # Windows deployment script
│── API_DOCUMENTATION.md   # Complete API documentation
└── README.md              # This file
```

## 🚀 Quick Start

### Option 1: Run Locally

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the API**
   ```bash
   python src/churn_prediction_backend.py
   ```

3. **Launch Dashboard** (in another terminal)
   ```bash
   streamlit run app/streamlit_dashboard.py
   ```

4. **Access the Application**
   - API: http://localhost:5000
   - Dashboard: http://localhost:8501

### Option 2: Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up -d

# Check health
curl http://localhost:5000/health
```

## 📋 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API information and status |
| GET | `/health` | Health check |
| GET | `/model_info` | Model details and metrics |
| GET | `/sample` | Sample input data |
| POST | `/predict` | Single customer prediction |
| POST | `/predict_batch` | Batch predictions |

## 🎯 Usage Examples

### Single Prediction
```python
import requests

# Customer data
customer = {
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
response = requests.post("http://localhost:5000/predict", json=customer)
result = response.json()

print(f"Churn Probability: {result['churn_probability']:.1%}")
print(f"Risk Level: {result['risk_level']}")
```

### Batch Prediction
```python
# Multiple customers
customers = [customer1, customer2, customer3]
response = requests.post("http://localhost:5000/predict_batch", json=customers)
results = response.json()
```

## � Key Features

### Machine Learning Pipeline
- **XGBoost Classifier** with optimized hyperparameters
- **35 Engineered Features** including usage patterns and service interactions
- **SMOTE** for class imbalance handling
- **SHAP** for model explainability

### Business Intelligence
- **Real-time Predictions** via REST API
- **Interactive Dashboard** with Plotly visualizations
- **Risk Segmentation** (Low/Medium/High)
- **Actionable Recommendations** based on churn probability

### Production Ready
- **Docker Containerization** for easy deployment
- **Health Monitoring** and error handling
- **Comprehensive Logging** and documentation
- **Scalable Architecture** with nginx reverse proxy

## � Model Insights

### Top Churn Predictors
1. **Total Charges** (40.33%) - Primary churn indicator
2. **International Plan** (29.54%) - Service-related factor
3. **Customer Service Calls** (21.73%) - Service quality impact
4. **Total Minutes** (9.32%) - Usage pattern indicator
5. **Voice Mail Plan** (7.44%) - Service adoption factor

### Business Recommendations
- **High Risk (>70%)**: Immediate contact within 24 hours
- **Medium Risk (30-70%)**: Include in proactive outreach
- **Low Risk (<30%)**: Monitor and consider upselling

## 🛠️ Development

### Prerequisites
- Python 3.8+
- pip package manager
- Docker (optional, for containerized deployment)

### Local Development Setup
```bash
# Clone or download the project
cd telecom-churn-prediction

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run tests
python src/test_api.py
```

### Training New Model
```bash
# Train model with new data
python src/train_model.py

# Model files will be saved to models/ directory
```

## 📚 Documentation

- **[API Documentation](API_DOCUMENTATION.md)** - Complete API reference
- **[Final Report](reports/Final_Report.md)** - Business and technical summary
- **[Jupyter Notebook](notebooks/)** - Complete EDA and modeling walkthrough

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## � Acknowledgments

- **Dataset**: Telecom Churn Dataset from Kaggle
- **Libraries**: XGBoost, SHAP, Flask, Streamlit, scikit-learn
- **Inspiration**: Real-world telecom churn prediction challenges

## 📞 Contact

**Developer**: GauravPatil2515
**Project**: Telecom Churn Prediction System
**Date**: August 29, 2025

---

⭐ **Star this repository** if you find it helpful!
