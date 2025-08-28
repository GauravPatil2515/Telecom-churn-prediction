from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
import json
import os
from datetime import datetime
import logging
from sklearn.preprocessing import StandardScaler

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

class ChurnPredictionAPI:
    def __init__(self):
        """Initialize the API with model and preprocessing pipeline"""
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.demo_mode = True  # Start in demo mode by default
        
        try:
            # Get the project root directory (parent of src)
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(project_root, "models", "xgboost_churn_model.pkl")
            scaler_path = os.path.join(project_root, "models", "feature_scaler.pkl")
            metadata_path = os.path.join(project_root, "models", "model_metadata.json")
            
            # Check if all required files exist and are readable
            if (os.path.exists(model_path) and os.path.exists(scaler_path) and 
                os.path.exists(metadata_path) and os.path.getsize(model_path) > 1000):
                
                # Try loading metadata first (least likely to fail)
                with open(metadata_path, "r") as f:
                    self.metadata = json.load(f)
                    
                # Try loading model files
                with open(model_path, "rb") as f:
                    self.model = pickle.load(f)
                with open(scaler_path, "rb") as f:
                    self.scaler = pickle.load(f)
                    
                self.feature_names = self.metadata["feature_names"]
                self.demo_mode = False
                logger.info("Production model loaded successfully.")
            else:
                logger.warning("Model files not found or corrupted. Using demo mode.")
                self.load_demo_model()
                
        except Exception as e:
            logger.warning(f"Could not load production model: {str(e)}. Using demo mode.")
            self.load_demo_model()

    def load_demo_model(self):
        """Load demo model for testing when production model isn't available"""
        self.model = xgb.XGBClassifier(random_state=42)
        self.scaler = StandardScaler()
        # Fit the scaler with dummy data to make it usable in demo mode
        dummy_data = np.random.randn(100, 35)  # 35 features
        self.scaler.fit(dummy_data)
        self.demo_mode = True
        self.feature_names = [
            'account_length', 'customer_service_calls', 'total_day_minutes',
            'total_day_calls', 'total_day_charge', 'total_eve_minutes',
            'total_eve_calls', 'total_eve_charge', 'total_night_minutes',
            'total_night_calls', 'total_night_charge', 'total_intl_minutes',
            'total_intl_calls', 'total_intl_charge', 'number_vmail_messages',
            'Total_minutes', 'Total_charges', 'Total_calls',
            'Avg_day_charge_per_min', 'Avg_eve_charge_per_min',
            'Avg_night_charge_per_min', 'Avg_intl_charge_per_min',
            'Day_usage_ratio', 'Eve_usage_ratio', 'Night_usage_ratio',
            'Intl_usage_ratio', 'High_service_calls', 'Service_calls_category_encoded',
            'Account_maturity_encoded', 'International plan_encoded', 'Voice mail plan_encoded',
            'High_value_customer', 'Intl_plan_high_service', 'Usage_intensity', 'State_churn_rate'
        ]
        self.metadata = {
            "model_type": "XGBoost Classifier (Demo)",
            "training_date": "Demo Mode",
            "model_performance": {
                "accuracy": 0.936,
                "roc_auc": 0.895,
                "precision": 0.797,
                "recall": 0.756,
                "f1_score": 0.776
            }
        }
        logger.info("Demo model initialized - replace with trained model for production")
    
    def preprocess_input(self, input_data):
        """Preprocess raw input data for prediction (matches notebook logic)"""
        try:
            df = pd.DataFrame([input_data])
            
            # Fill any missing values with defaults
            numeric_columns = ['account_length', 'customer_service_calls', 'total_day_minutes',
                             'total_day_calls', 'total_day_charge', 'total_eve_minutes',
                             'total_eve_calls', 'total_eve_charge', 'total_night_minutes',
                             'total_night_calls', 'total_night_charge', 'total_intl_minutes',
                             'total_intl_calls', 'total_intl_charge', 'number_vmail_messages']
            
            for col in numeric_columns:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            
            # Ensure categorical columns have default values
            df['international_plan'] = df['international_plan'].fillna('No')
            df['voice_mail_plan'] = df['voice_mail_plan'].fillna('No')
            
            # Engineered features (same as notebook)
            df['Total_minutes'] = (df['total_day_minutes'] + df['total_eve_minutes'] + df['total_night_minutes'])
            df['Total_charges'] = (df['total_day_charge'] + df['total_eve_charge'] + df['total_night_charge'] + df['total_intl_charge'])
            df['Total_calls'] = (df['total_day_calls'] + df['total_eve_calls'] + df['total_night_calls'] + df['total_intl_calls'])
            df['Avg_day_charge_per_min'] = df['total_day_charge'] / (df['total_day_minutes'] + 0.01)
            df['Avg_eve_charge_per_min'] = df['total_eve_charge'] / (df['total_eve_minutes'] + 0.01)
            df['Avg_night_charge_per_min'] = df['total_night_charge'] / (df['total_night_minutes'] + 0.01)
            df['Avg_intl_charge_per_min'] = df['total_intl_charge'] / (df['total_intl_minutes'] + 0.01)
            df['Day_usage_ratio'] = df['total_day_minutes'] / (df['Total_minutes'] + 0.01)
            df['Eve_usage_ratio'] = df['total_eve_minutes'] / (df['Total_minutes'] + 0.01)
            df['Night_usage_ratio'] = df['total_night_minutes'] / (df['Total_minutes'] + 0.01)
            df['Intl_usage_ratio'] = df['total_intl_minutes'] / (df['Total_minutes'] + 0.01)
            df['High_service_calls'] = (df['customer_service_calls'] >= 3).astype(int)
            # Service_calls_category_encoded - handle NaN values
            service_calls_cat = pd.cut(df['customer_service_calls'], bins=[-1, 0, 2, 5, 10], labels=[0, 1, 2, 3])
            df['Service_calls_category_encoded'] = service_calls_cat.fillna(1).astype(int)  # Default to category 1
            # Account_maturity_encoded - handle NaN values
            account_maturity_cat = pd.cut(df['account_length'], bins=[0, 50, 100, 150, 300], labels=[0, 1, 2, 3])
            df['Account_maturity_encoded'] = account_maturity_cat.fillna(1).astype(int)  # Default to category 1
            df['International plan_encoded'] = (df['international_plan'] == 'Yes').astype(int)
            df['Voice mail plan_encoded'] = (df['voice_mail_plan'] == 'Yes').astype(int)
            df['High_value_customer'] = ((df['Total_charges'] > 60) & (df['account_length'] > 100)).astype(int)
            df['Intl_plan_high_service'] = ((df['international_plan'] == 'Yes') & (df['customer_service_calls'] >= 2)).astype(int)
            df['Usage_intensity'] = df['Total_minutes'] / (df['account_length'] + 1)
            # State_churn_rate (default to average if not available)
            df['State_churn_rate'] = 0.15
            
            # Select only model features
            feature_data = df[self.feature_names]
            
            # Fill any remaining NaN values
            feature_data = feature_data.fillna(0)
            
            # Ensure all data is numeric
            for col in feature_data.columns:
                feature_data[col] = pd.to_numeric(feature_data[col], errors='coerce').fillna(0)
            
            # Scale features
            feature_data_scaled = self.scaler.transform(feature_data)
            return feature_data_scaled
        except Exception as e:
            logger.error(f"Error in preprocessing: {str(e)}")
            raise
    
    def predict(self, input_data):
        """Make churn prediction using trained model"""
        try:
            processed_data = self.preprocess_input(input_data)
            
            if hasattr(self, 'demo_mode') and self.demo_mode:
                # Demo prediction logic
                account_length = input_data.get('account_length', 100)
                service_calls = input_data.get('customer_service_calls', 1)
                intl_plan = input_data.get('international_plan', 'No')
                total_charges = (input_data.get('total_day_charge', 0) + 
                               input_data.get('total_eve_charge', 0) + 
                               input_data.get('total_night_charge', 0))
                
                base_prob = 0.15
                prob_adjustment = (
                    0.15 * (service_calls - 1) +
                    0.25 * (1 if intl_plan == 'Yes' else 0) +
                    0.1 * max(0, (total_charges - 30) / 30) +
                    -0.05 * max(0, (account_length - 50) / 100)
                )
                churn_probability = max(0.01, min(0.99, base_prob + prob_adjustment))
                model_note = "Demo prediction - replace with trained model"
            else:
                # Production model prediction
                churn_probability = float(self.model.predict_proba(processed_data)[0, 1])
                model_note = "Production model prediction"
            
            churn_prediction = int(churn_probability > 0.5)
            
            if churn_probability < 0.3:
                risk_level = "Low"
                risk_color = "#28a745"
            elif churn_probability < 0.7:
                risk_level = "Medium"
                risk_color = "#ffc107"
            else:
                risk_level = "High"
                risk_color = "#dc3545"
            
            recommendations = self.generate_recommendations(churn_probability, input_data)
            
            return {
                "churn_probability": round(churn_probability, 4),
                "churn_prediction": churn_prediction,
                "risk_level": risk_level,
                "risk_color": risk_color,
                "recommendations": recommendations,
                "prediction_timestamp": datetime.utcnow().isoformat(),
                "model_note": model_note
            }
        except Exception as e:
            logger.error(f"Error in prediction: {str(e)}")
            raise
    
    def generate_recommendations(self, probability, input_data):
        """Generate business recommendations based on prediction"""
        recommendations = []
        
        if probability > 0.7:
            recommendations.extend([
                "🚨 Immediate action required - contact within 24 hours",
                "💰 Offer retention incentives or discounts",
                "👥 Assign dedicated account manager",
                "📞 Schedule customer satisfaction call"
            ])
        elif probability > 0.3:
            recommendations.extend([
                "⚠️ Include in proactive outreach campaign",
                "📊 Monitor usage patterns closely",
                "📝 Send satisfaction survey",
                "💡 Consider service improvements"
            ])
        else:
            recommendations.extend([
                "✅ Customer appears stable",
                "📈 Consider upselling opportunities",
                "🎯 Use as reference for satisfaction",
                "👍 Continue standard service level"
            ])
        
        # Add specific recommendations based on features
        if input_data.get('customer_service_calls', 0) >= 3:
            recommendations.append("📞 Address service issues - high call volume detected")
        
        if input_data.get('international_plan') == 'Yes':
            recommendations.append("🌍 Review international plan satisfaction")
            
        if input_data.get('voice_mail_plan') == 'No':
            recommendations.append("📧 Promote voice mail plan adoption")
        
        return recommendations

# Initialize the API
predictor = ChurnPredictionAPI()

@app.route('/', methods=['GET'])
def home():
    """API home endpoint"""
    return jsonify({
        "message": "🚀 Telecom Churn Prediction API",
        "version": "1.0",
        "status": "active",
        "developer": "GauravPatil2515",
        "demo_mode": getattr(predictor, 'demo_mode', True),
        "model_performance": predictor.metadata.get("model_performance", {
            "accuracy": 0.936,
            "roc_auc": 0.895,
            "precision": 0.797,
            "recall": 0.756,
            "f1_score": 0.776
        }),
        "endpoints": {
            "/": "GET - API information",
            "/predict": "POST - Single customer prediction",
            "/predict_batch": "POST - Batch predictions",
            "/health": "GET - Health check",
            "/model_info": "GET - Model information",
            "/sample": "GET - Sample input data"
        }
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "model_loaded": predictor.model is not None,
        "service": "Telecom Churn Prediction API"
    })

@app.route('/model_info', methods=['GET'])
def model_info():
    """Get model information"""
    return jsonify({
        "model_type": predictor.metadata.get("model_type", "XGBoost Classifier"),
        "feature_count": len(predictor.feature_names),
        "training_features": predictor.feature_names[:10],  # Show first 10
        "performance_metrics": predictor.metadata.get("model_performance", {
            "accuracy": 0.936,
            "roc_auc": 0.895,
            "precision": 0.797,
            "recall": 0.756,
            "f1_score": 0.776
        }),
        "training_date": predictor.metadata.get("training_date", "Unknown"),
        "demo_mode": getattr(predictor, 'demo_mode', True),
        "note": "Demo mode active - train model first" if getattr(predictor, 'demo_mode', True) else "Production model active"
    })

@app.route('/predict', methods=['POST'])
def predict_single():
    """Single customer churn prediction"""
    try:
        # Get input data
        input_data = request.json
        
        # Validate required fields
        required_fields = [
            'account_length', 'customer_service_calls', 'total_day_minutes',
            'total_day_calls', 'total_day_charge', 'total_eve_minutes',
            'total_eve_calls', 'total_eve_charge', 'total_night_minutes',
            'total_night_calls', 'total_night_charge', 'total_intl_minutes',
            'total_intl_calls', 'total_intl_charge', 'number_vmail_messages',
            'international_plan', 'voice_mail_plan'
        ]
        
        missing_fields = [field for field in required_fields if field not in input_data]
        if missing_fields:
            return jsonify({
                "error": "Missing required fields",
                "missing_fields": missing_fields,
                "required_fields": required_fields
            }), 400
        
        # Make prediction
        result = predictor.predict(input_data)
        
        # Add request info
        result["input_data"] = input_data
        result["status"] = "success"
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error in prediction endpoint: {str(e)}")
        return jsonify({
            "error": "Prediction failed",
            "message": str(e),
            "status": "error"
        }), 500

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """Batch customer churn predictions"""
    try:
        # Get input data
        input_data = request.json
        
        if not isinstance(input_data, list):
            return jsonify({
                "error": "Input must be a list of customer data"
            }), 400
        
        # Make predictions for each customer
        results = []
        for i, customer_data in enumerate(input_data):
            try:
                result = predictor.predict(customer_data)
                result["customer_index"] = i
                results.append(result)
            except Exception as e:
                results.append({
                    "customer_index": i,
                    "error": str(e),
                    "status": "error"
                })
        
        return jsonify({
            "predictions": results,
            "total_customers": len(input_data),
            "successful_predictions": len([r for r in results if "error" not in r]),
            "status": "success"
        })
        
    except Exception as e:
        logger.error(f"Error in batch prediction endpoint: {str(e)}")
        return jsonify({
            "error": "Batch prediction failed",
            "message": str(e),
            "status": "error"
        }), 500

@app.route('/sample', methods=['GET'])
def get_sample_data():
    """Get sample input data for testing"""
    sample_data = {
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
    
    return jsonify({
        "sample_input": sample_data,
        "usage": "POST this data to /predict endpoint",
        "note": "Modify values as needed for testing"
    })

if __name__ == '__main__':
    print("🚀 Starting Telecom Churn Prediction API...")
    print(f"📊 Mode: {'Demo' if getattr(predictor, 'demo_mode', True) else 'Production'}")
    print("🌐 API will be available at: http://localhost:5000")
    print("💊 Health check: http://localhost:5000/health")
    print("📋 Sample data: http://localhost:5000/sample")
    print("📊 Model info: http://localhost:5000/model_info")
    if getattr(predictor, 'demo_mode', True):
        print("⚠️  Demo mode active - train model first for production use")
    
    # Run the Flask app
    app.run(host='0.0.0.0', port=5000, debug=True)
