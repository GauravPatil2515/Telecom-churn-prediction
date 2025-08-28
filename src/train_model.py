import kagglehub
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
import xgboost as xgb
from sklearn.metrics import (classification_report, confusion_matrix,
                           roc_auc_score, roc_curve, precision_recall_curve,
                           accuracy_score, precision_score, recall_score, f1_score)
import pickle
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("🚀 TRAINING XGBOOST CHURN PREDICTION MODEL")
print("=" * 60)
print(f"📅 Training Date: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")
print(f"👤 ML Engineer: GauravPatil2515")
print("=" * 60)

# ==========================================
# SECTION 1: DATA LOADING & PREPARATION
# ==========================================
print(f"\n📊 SECTION 1: DATA LOADING & PREPARATION")

# Download and load dataset
print("📥 Loading telecom churn dataset...")
path = kagglehub.dataset_download("mnassrib/telecom-churn-datasets")

# Find CSV files
csv_files = []
for root, dirs, files in os.walk(path):
    for file in files:
        if file.endswith('.csv'):
            csv_files.append(os.path.join(root, file))

# Use the larger dataset (80% split)
main_file = [f for f in csv_files if '80' in f][0] if any('80' in f for f in csv_files) else csv_files[0]
print(f"📄 Using dataset: {os.path.basename(main_file)}")

# Load dataset
df = pd.read_csv(main_file)
print(f"✅ Dataset loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")

# ==========================================
# SECTION 2: FEATURE ENGINEERING
# ==========================================
print(f"\n🔧 SECTION 2: FEATURE ENGINEERING")

# Create a copy of the original dataset
df_processed = df.copy()

# 2.1 Create usage-based features
print("📈 Creating usage-based features...")
df_processed['Total_minutes'] = (df_processed['Total day minutes'] +
                                df_processed['Total eve minutes'] +
                                df_processed['Total night minutes'])

df_processed['Total_charges'] = (df_processed['Total day charge'] +
                                df_processed['Total eve charge'] +
                                df_processed['Total night charge'] +
                                df_processed['Total intl charge'])

df_processed['Total_calls'] = (df_processed['Total day calls'] +
                              df_processed['Total eve calls'] +
                              df_processed['Total night calls'] +
                              df_processed['Total intl calls'])

# Charge per minute features
df_processed['Avg_day_charge_per_min'] = df_processed['Total day charge'] / (df_processed['Total day minutes'] + 0.01)
df_processed['Avg_eve_charge_per_min'] = df_processed['Total eve charge'] / (df_processed['Total eve minutes'] + 0.01)
df_processed['Avg_night_charge_per_min'] = df_processed['Total night charge'] / (df_processed['Total night minutes'] + 0.01)
df_processed['Avg_intl_charge_per_min'] = df_processed['Total intl charge'] / (df_processed['Total intl minutes'] + 0.01)

# Usage ratios
df_processed['Day_usage_ratio'] = df_processed['Total day minutes'] / (df_processed['Total_minutes'] + 0.01)
df_processed['Eve_usage_ratio'] = df_processed['Total eve minutes'] / (df_processed['Total_minutes'] + 0.01)
df_processed['Night_usage_ratio'] = df_processed['Total night minutes'] / (df_processed['Total_minutes'] + 0.01)
df_processed['Intl_usage_ratio'] = df_processed['Total intl minutes'] / (df_processed['Total_minutes'] + 0.01)

print("✅ Created 12 usage-based features")

# 2.2 Create service-based features
print("📞 Creating service-based features...")
df_processed['High_service_calls'] = (df_processed['Customer service calls'] >= 3).astype(int)
df_processed['Service_calls_category_encoded'] = pd.cut(df_processed['Customer service calls'],
                                               bins=[-1, 0, 2, 5, 10],
                                               labels=[0, 1, 2, 3]).astype(int)
df_processed['Account_maturity_encoded'] = pd.cut(df_processed['Account length'],
                                        bins=[0, 50, 100, 150, 300],
                                        labels=[0, 1, 2, 3]).astype(int)

print("✅ Created 3 service-based features")

# 2.3 Create interaction features
print("🔗 Creating interaction features...")
df_processed['International plan_encoded'] = (df_processed['International plan'] == 'Yes').astype(int)
df_processed['Voice mail plan_encoded'] = (df_processed['Voice mail plan'] == 'Yes').astype(int)
df_processed['High_value_customer'] = ((df_processed['Total_charges'] > 60) &
                                      (df_processed['Account length'] > 100)).astype(int)
df_processed['Intl_plan_high_service'] = ((df_processed['International plan'] == 'Yes') &
                                         (df_processed['Customer service calls'] >= 2)).astype(int)
df_processed['Usage_intensity'] = df_processed['Total_minutes'] / (df_processed['Account length'] + 1)
df_processed['State_churn_rate'] = 0.15  # Default average churn rate

print("✅ Created 6 interaction features")

# ==========================================
# SECTION 3: FEATURE SELECTION & PREPARATION
# ==========================================
print(f"\n🎯 SECTION 3: FEATURE SELECTION & PREPARATION")

# Select features for modeling
feature_columns = [
    # Original numerical features
    'Account length', 'Customer service calls',
    'Total day minutes', 'Total day calls', 'Total day charge',
    'Total eve minutes', 'Total eve calls', 'Total eve charge',
    'Total night minutes', 'Total night calls', 'Total night charge',
    'Total intl minutes', 'Total intl calls', 'Total intl charge',
    'Number vmail messages',

    # Engineered features
    'Total_minutes', 'Total_charges', 'Total_calls',
    'Avg_day_charge_per_min', 'Avg_eve_charge_per_min', 'Avg_night_charge_per_min', 'Avg_intl_charge_per_min',
    'Day_usage_ratio', 'Eve_usage_ratio', 'Night_usage_ratio', 'Intl_usage_ratio',
    'Usage_intensity',

    # Encoded categorical features
    'International plan_encoded', 'Voice mail plan_encoded',
    'High_service_calls', 'Service_calls_category_encoded', 'Account_maturity_encoded',
    'High_value_customer', 'Intl_plan_high_service', 'State_churn_rate'
]

# Prepare feature matrix and target
X = df_processed[feature_columns]
y = df_processed['Churn'].astype(int)

print(f"📊 Feature Matrix: {X.shape}")
print(f"🎯 Target Vector: {y.shape}")
print(f"📋 Selected Features: {len(feature_columns)}")

# ==========================================
# SECTION 4: TRAIN-TEST SPLIT & SCALING
# ==========================================
print(f"\n📊 SECTION 4: TRAIN-TEST SPLIT & SCALING")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"📈 Training Set: {X_train.shape[0]:,} samples")
print(f"📉 Test Set: {X_test.shape[0]:,} samples")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✅ Features scaled using StandardScaler")

# ==========================================
# SECTION 5: HANDLE CLASS IMBALANCE
# ==========================================
print(f"\n⚖️ SECTION 5: HANDLE CLASS IMBALANCE")

# Check class distribution
churn_counts = y_train.value_counts()
print(f"📊 Original Class Distribution:")
print(f"  📉 No Churn (0): {churn_counts[0]:,} ({churn_counts[0]/len(y_train):.1%})")
print(f"  📈 Churn (1): {churn_counts[1]:,} ({churn_counts[1]/len(y_train):.1%})")

# Apply SMOTE
smote = SMOTE(random_state=42, sampling_strategy='auto')
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)

balanced_counts = pd.Series(y_train_balanced).value_counts()
print(f"📊 Balanced Class Distribution:")
print(f"  📉 No Churn (0): {balanced_counts[0]:,} ({balanced_counts[0]/len(y_train_balanced):.1%})")
print(f"  📈 Churn (1): {balanced_counts[1]:,} ({balanced_counts[1]/len(y_train_balanced):.1%})")

# ==========================================
# SECTION 6: XGBOOST MODEL TRAINING
# ==========================================
print(f"\n🚀 SECTION 6: XGBOOST MODEL TRAINING")

# Best parameters from Optuna optimization (from notebook)
best_params = {
    'n_estimators': 100,
    'max_depth': 4,
    'learning_rate': 0.011662890273931383,
    'subsample': 0.7301321323053057,
    'colsample_bytree': 0.7554709158757928,
    'reg_alpha': 2.713490317738959,
    'reg_lambda': 8.287375091519294,
    'min_child_weight': 4,
    'random_state': 42,
    'eval_metric': 'logloss'
}

print("🏆 Training final XGBoost model with optimized parameters...")
print(f"📊 Parameters: n_estimators={best_params['n_estimators']}, max_depth={best_params['max_depth']}, learning_rate={best_params['learning_rate']:.4f}")

# Train the model
best_xgb = xgb.XGBClassifier(**best_params)
best_xgb.fit(X_train_balanced, y_train_balanced)

print("✅ Model training completed!")

# ==========================================
# SECTION 7: MODEL EVALUATION
# ==========================================
print(f"\n📊 SECTION 7: MODEL EVALUATION")

# Make predictions
final_pred = best_xgb.predict(X_test_scaled)
final_pred_proba = best_xgb.predict_proba(X_test_scaled)[:, 1]

# Calculate metrics
final_metrics = {
    'Accuracy': accuracy_score(y_test, final_pred),
    'Precision': precision_score(y_test, final_pred),
    'Recall': recall_score(y_test, final_pred),
    'F1-Score': f1_score(y_test, final_pred),
    'ROC-AUC': roc_auc_score(y_test, final_pred_proba)
}

print("🎯 Final Model Performance:")
for metric, value in final_metrics.items():
    print(f"  📊 {metric}: {value:.4f}")

# ==========================================
# SECTION 8: SAVE MODEL & FILES
# ==========================================
print(f"\n💾 SECTION 8: SAVE MODEL & FILES")

# Create models directory
models_dir = "models"
if not os.path.exists(models_dir):
    os.makedirs(models_dir)

# Save the trained model
model_path = os.path.join(models_dir, "xgboost_churn_model.pkl")
with open(model_path, 'wb') as f:
    pickle.dump(best_xgb, f)
print(f"✅ XGBoost model saved: {model_path}")

# Save the scaler
scaler_path = os.path.join(models_dir, "feature_scaler.pkl")
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)
print(f"✅ Feature scaler saved: {scaler_path}")

# Save model metadata
metadata = {
    "model_type": "XGBoost Classifier",
    "training_date": datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S'),
    "feature_names": feature_columns,
    "model_performance": final_metrics,
    "best_params": best_params,
    "input_features": {
        "account_length": "int",
        "customer_service_calls": "int",
        "total_day_minutes": "float",
        "total_day_calls": "int",
        "total_day_charge": "float",
        "total_eve_minutes": "float",
        "total_eve_calls": "int",
        "total_eve_charge": "float",
        "total_night_minutes": "float",
        "total_night_calls": "int",
        "total_night_charge": "float",
        "total_intl_minutes": "float",
        "total_intl_calls": "int",
        "total_intl_charge": "float",
        "number_vmail_messages": "int",
        "international_plan": "str",
        "voice_mail_plan": "str",
        "state": "str"
    }
}

metadata_path = os.path.join(models_dir, "model_metadata.json")
with open(metadata_path, 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"✅ Model metadata saved: {metadata_path}")

print(f"\n📁 Model files created:")
print(f"  🤖 {model_path}")
print(f"  ⚖️ {scaler_path}")
print(f"  📋 {metadata_path}")

# ==========================================
# SECTION 9: FINAL SUMMARY
# ==========================================
print(f"\n🏆 TRAINING SUMMARY")
print("=" * 40)
print(f"📊 Dataset: {df.shape[0]:,} customers, {len(feature_columns)} features")
print(f"🎯 Model: XGBoost Classifier (Optimized)")
print(f"📈 ROC-AUC Score: {final_metrics['ROC-AUC']:.4f}")
print(f"⚖️ Precision: {final_metrics['Precision']:.4f}")
print(f"🔍 Recall: {final_metrics['Recall']:.4f}")
print(f"🎯 Accuracy: {final_metrics['Accuracy']:.4f}")
print(f"💾 Model saved for production deployment")
print(f"✅ Training completed successfully!")
print(f"📅 Completed at: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")
print("=" * 60)
