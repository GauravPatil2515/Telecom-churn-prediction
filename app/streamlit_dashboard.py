import streamlit as st
import pandas as pd
import numpy as np
import requests
import json
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from datetime import datetime, timedelta

# Configure page
st.set_page_config(
    page_title="📊 Telecom Churn Prediction Dashboard",
    page_icon="📞",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .prediction-high {
        background-color: #ffe6e6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #dc3545;
    }
    .prediction-medium {
        background-color: #fff8e1;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ffc107;
    }
    .prediction-low {
        background-color: #e8f5e8;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
    }
</style>
""", unsafe_allow_html=True)

# API Configuration
API_BASE_URL = "http://localhost:5000"

class ChurnDashboard:
    def __init__(self):
        self.api_url = API_BASE_URL
        
    def check_api_health(self):
        """Check if API is running"""
        try:
            response = requests.get(f"{self.api_url}/health", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def get_api_info(self):
        """Get API information"""
        try:
            response = requests.get(f"{self.api_url}/", timeout=5)
            if response.status_code == 200:
                return response.json()
            return None
        except:
            return None
    
    def get_sample_data(self):
        """Get sample data from API"""
        try:
            response = requests.get(f"{self.api_url}/sample", timeout=5)
            if response.status_code == 200:
                return response.json()["sample_input"]
            return None
        except:
            return None
    
    def predict_churn(self, customer_data):
        """Make prediction using API"""
        try:
            response = requests.post(f"{self.api_url}/predict", json=customer_data, timeout=10)
            if response.status_code == 200:
                return response.json()
            else:
                return {"error": response.json().get("message", "Unknown error")}
        except Exception as e:
            return {"error": str(e)}

def main():
    dashboard = ChurnDashboard()
    
    # Header
    st.markdown('<div class="main-header">📞 Telecom Churn Prediction Dashboard</div>', unsafe_allow_html=True)
    
    # Check API health
    api_healthy = dashboard.check_api_health()
    
    if not api_healthy:
        st.error("🚨 **API Server Not Running!** Please start the Flask API server first.")
        st.code("python churn_prediction_backend.py", language="bash")
        st.stop()
    
    # API Status
    api_info = dashboard.get_api_info()
    with st.sidebar:
        st.header("🔧 System Status")
        if api_info:
            st.success("✅ API Connected")
            st.info(f"Mode: {'🧪 Demo' if api_info.get('demo_mode') else '🚀 Production'}")
            if api_info.get('demo_mode'):
                st.warning("⚠️ Using demo model - train model for production")
        else:
            st.error("❌ API Error")
    
    # Sidebar Navigation
    st.sidebar.header("📋 Navigation")
    page = st.sidebar.selectbox(
        "Choose Page",
        ["🎯 Single Prediction", "📊 Batch Analysis", "📈 Analytics Dashboard", "⚙️ Model Info"]
    )
    
    if page == "🎯 Single Prediction":
        single_prediction_page(dashboard)
    elif page == "📊 Batch Analysis":
        batch_analysis_page(dashboard)
    elif page == "📈 Analytics Dashboard":
        analytics_dashboard_page(dashboard)
    elif page == "⚙️ Model Info":
        model_info_page(dashboard)

def single_prediction_page(dashboard):
    """Single customer prediction page"""
    st.header("🎯 Single Customer Churn Prediction")
    
    # Get sample data for defaults
    sample_data = dashboard.get_sample_data()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Customer Information")
        
        # Basic Info
        account_length = st.number_input("Account Length (days)", 
                                       value=sample_data.get('account_length', 128) if sample_data else 128,
                                       min_value=1, max_value=500, step=1)
        
        customer_service_calls = st.number_input("Customer Service Calls", 
                                                value=sample_data.get('customer_service_calls', 1) if sample_data else 1,
                                                min_value=0, max_value=20, step=1)
        
        international_plan = st.selectbox("International Plan", ["No", "Yes"],
                                         index=0 if sample_data and sample_data.get('international_plan') == 'No' else 1)
        
        voice_mail_plan = st.selectbox("Voice Mail Plan", ["No", "Yes"],
                                      index=0 if sample_data and sample_data.get('voice_mail_plan') == 'No' else 1)
        
        number_vmail_messages = st.number_input("Voice Mail Messages", 
                                              value=sample_data.get('number_vmail_messages', 0) if sample_data else 0,
                                              min_value=0, max_value=100, step=1)
    
    with col2:
        st.subheader("📞 Usage Statistics")
        
        # Day usage
        st.write("**Day Usage**")
        total_day_minutes = st.number_input("Day Minutes", 
                                          value=sample_data.get('total_day_minutes', 265.1) if sample_data else 265.1,
                                          min_value=0.0, max_value=500.0, step=0.1)
        total_day_calls = st.number_input("Day Calls", 
                                        value=sample_data.get('total_day_calls', 110) if sample_data else 110,
                                        min_value=0, max_value=200, step=1)
        total_day_charge = st.number_input("Day Charge ($)", 
                                         value=sample_data.get('total_day_charge', 45.07) if sample_data else 45.07,
                                         min_value=0.0, max_value=100.0, step=0.01)
        
        # Evening usage
        st.write("**Evening Usage**")
        total_eve_minutes = st.number_input("Evening Minutes", 
                                          value=sample_data.get('total_eve_minutes', 197.4) if sample_data else 197.4,
                                          min_value=0.0, max_value=500.0, step=0.1)
        total_eve_calls = st.number_input("Evening Calls", 
                                        value=sample_data.get('total_eve_calls', 99) if sample_data else 99,
                                        min_value=0, max_value=200, step=1)
        total_eve_charge = st.number_input("Evening Charge ($)", 
                                         value=sample_data.get('total_eve_charge', 16.78) if sample_data else 16.78,
                                         min_value=0.0, max_value=100.0, step=0.01)
    
    # Night and International usage in expandable sections
    with st.expander("🌙 Night Usage Details"):
        col1, col2, col3 = st.columns(3)
        with col1:
            total_night_minutes = st.number_input("Night Minutes", 
                                                value=sample_data.get('total_night_minutes', 244.7) if sample_data else 244.7,
                                                min_value=0.0, max_value=500.0, step=0.1)
        with col2:
            total_night_calls = st.number_input("Night Calls", 
                                              value=sample_data.get('total_night_calls', 91) if sample_data else 91,
                                              min_value=0, max_value=200, step=1)
        with col3:
            total_night_charge = st.number_input("Night Charge ($)", 
                                               value=sample_data.get('total_night_charge', 11.01) if sample_data else 11.01,
                                               min_value=0.0, max_value=100.0, step=0.01)
    
    with st.expander("🌍 International Usage Details"):
        col1, col2, col3 = st.columns(3)
        with col1:
            total_intl_minutes = st.number_input("International Minutes", 
                                               value=sample_data.get('total_intl_minutes', 10.0) if sample_data else 10.0,
                                               min_value=0.0, max_value=100.0, step=0.1)
        with col2:
            total_intl_calls = st.number_input("International Calls", 
                                             value=sample_data.get('total_intl_calls', 3) if sample_data else 3,
                                             min_value=0, max_value=50, step=1)
        with col3:
            total_intl_charge = st.number_input("International Charge ($)", 
                                              value=sample_data.get('total_intl_charge', 2.70) if sample_data else 2.70,
                                              min_value=0.0, max_value=50.0, step=0.01)
    
    # Predict button
    if st.button("🔮 Predict Churn", type="primary", use_container_width=True):
        # Prepare customer data
        customer_data = {
            "account_length": int(account_length),
            "customer_service_calls": int(customer_service_calls),
            "total_day_minutes": float(total_day_minutes),
            "total_day_calls": int(total_day_calls),
            "total_day_charge": float(total_day_charge),
            "total_eve_minutes": float(total_eve_minutes),
            "total_eve_calls": int(total_eve_calls),
            "total_eve_charge": float(total_eve_charge),
            "total_night_minutes": float(total_night_minutes),
            "total_night_calls": int(total_night_calls),
            "total_night_charge": float(total_night_charge),
            "total_intl_minutes": float(total_intl_minutes),
            "total_intl_calls": int(total_intl_calls),
            "total_intl_charge": float(total_intl_charge),
            "number_vmail_messages": int(number_vmail_messages),
            "international_plan": international_plan,
            "voice_mail_plan": voice_mail_plan
        }
        
        # Make prediction
        with st.spinner("🔮 Making prediction..."):
            result = dashboard.predict_churn(customer_data)
        
        if "error" in result:
            st.error(f"❌ Prediction failed: {result['error']}")
        else:
            # Display results
            st.success("✅ Prediction completed!")
            
            # Main prediction result
            churn_prob = result['churn_probability']
            risk_level = result['risk_level']
            
            if risk_level == "High":
                st.markdown(f'''
                <div class="prediction-high">
                    <h3>🚨 High Churn Risk</h3>
                    <h2>{churn_prob:.1%} probability of churning</h2>
                    <p><strong>Risk Level:</strong> {risk_level}</p>
                </div>
                ''', unsafe_allow_html=True)
            elif risk_level == "Medium":
                st.markdown(f'''
                <div class="prediction-medium">
                    <h3>⚠️ Medium Churn Risk</h3>
                    <h2>{churn_prob:.1%} probability of churning</h2>
                    <p><strong>Risk Level:</strong> {risk_level}</p>
                </div>
                ''', unsafe_allow_html=True)
            else:
                st.markdown(f'''
                <div class="prediction-low">
                    <h3>✅ Low Churn Risk</h3>
                    <h2>{churn_prob:.1%} probability of churning</h2>
                    <p><strong>Risk Level:</strong> {risk_level}</p>
                </div>
                ''', unsafe_allow_html=True)
            
            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = churn_prob * 100,
                title = {'text': "Churn Probability %"},
                delta = {'reference': 50},
                gauge = {'axis': {'range': [None, 100]},
                        'bar': {'color': result.get('risk_color', '#1f77b4')},
                        'steps': [
                            {'range': [0, 30], 'color': "lightgreen"},
                            {'range': [30, 70], 'color': "yellow"},
                            {'range': [70, 100], 'color': "lightcoral"}],
                        'threshold': {'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75, 'value': 90}}))
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Recommendations
            st.subheader("💡 Recommendations")
            for i, rec in enumerate(result['recommendations'], 1):
                st.write(f"{i}. {rec}")
            
            # Additional details
            with st.expander("📊 Prediction Details"):
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Churn Prediction", "Will Churn" if result['churn_prediction'] else "Will Stay")
                    st.metric("Risk Level", risk_level)
                with col2:
                    st.metric("Confidence", f"{churn_prob:.1%}")
                    st.info(f"Model: {result.get('model_note', 'N/A')}")

def batch_analysis_page(dashboard):
    """Batch analysis page"""
    st.header("📊 Batch Customer Analysis")
    
    # Upload CSV option
    st.subheader("📁 Upload Customer Data")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded {len(df)} customers")
            
            # Show data preview
            st.subheader("👀 Data Preview")
            st.dataframe(df.head(), use_container_width=True)
            
            # Required columns check
            required_cols = [
                'account_length', 'customer_service_calls', 'total_day_minutes',
                'total_day_calls', 'total_day_charge', 'total_eve_minutes',
                'total_eve_calls', 'total_eve_charge', 'total_night_minutes',
                'total_night_calls', 'total_night_charge', 'total_intl_minutes',
                'total_intl_calls', 'total_intl_charge', 'number_vmail_messages',
                'international_plan', 'voice_mail_plan'
            ]
            
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                st.error(f"❌ Missing required columns: {missing_cols}")
                return
            
            if st.button("🔮 Analyze All Customers", type="primary"):
                # Convert DataFrame to list of dicts
                customer_list = df[required_cols].to_dict('records')
                
                # Make batch prediction (simulate since our API doesn't have batch endpoint for large files)
                results = []
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i, customer in enumerate(customer_list):
                    status_text.text(f'Analyzing customer {i+1}/{len(customer_list)}...')
                    result = dashboard.predict_churn(customer)
                    if "error" not in result:
                        results.append({
                            'customer_id': i+1,
                            'churn_probability': result['churn_probability'],
                            'risk_level': result['risk_level'],
                            'churn_prediction': result['churn_prediction']
                        })
                    progress_bar.progress((i + 1) / len(customer_list))
                    time.sleep(0.1)  # Small delay to show progress
                
                status_text.text('Analysis complete!')
                
                # Create results DataFrame
                results_df = pd.DataFrame(results)
                df_with_results = df.copy()
                df_with_results = df_with_results.merge(results_df, left_index=True, right_on='customer_id', how='left')
                
                # Display results summary
                st.subheader("📈 Analysis Results")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Customers", len(results_df))
                with col2:
                    high_risk = len(results_df[results_df['risk_level'] == 'High'])
                    st.metric("High Risk", high_risk, delta=f"{high_risk/len(results_df)*100:.1f}%")
                with col3:
                    medium_risk = len(results_df[results_df['risk_level'] == 'Medium'])
                    st.metric("Medium Risk", medium_risk, delta=f"{medium_risk/len(results_df)*100:.1f}%")
                with col4:
                    low_risk = len(results_df[results_df['risk_level'] == 'Low'])
                    st.metric("Low Risk", low_risk, delta=f"{low_risk/len(results_df)*100:.1f}%")
                
                # Risk distribution chart
                risk_counts = results_df['risk_level'].value_counts()
                fig = px.pie(values=risk_counts.values, names=risk_counts.index, 
                           title="Risk Level Distribution",
                           color_discrete_map={'High': '#dc3545', 'Medium': '#ffc107', 'Low': '#28a745'})
                st.plotly_chart(fig, use_container_width=True)
                
                # Churn probability distribution
                fig = px.histogram(results_df, x='churn_probability', nbins=20, 
                                 title="Churn Probability Distribution")
                st.plotly_chart(fig, use_container_width=True)
                
                # Show detailed results
                st.subheader("📋 Detailed Results")
                st.dataframe(df_with_results, use_container_width=True)
                
                # Download results
                csv = df_with_results.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv,
                    file_name=f"churn_analysis_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
                
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
    else:
        # Show sample data format
        st.subheader("📋 Required CSV Format")
        sample_data = dashboard.get_sample_data()
        if sample_data:
            sample_df = pd.DataFrame([sample_data])
            st.dataframe(sample_df, use_container_width=True)
            
            # Download sample template
            csv = sample_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Sample Template",
                data=csv,
                file_name="customer_data_template.csv",
                mime="text/csv"
            )

def analytics_dashboard_page(dashboard):
    """Analytics dashboard page"""
    st.header("📈 Analytics Dashboard")
    
    # Generate sample analytics data (since we don't have historical data)
    st.info("📊 This page shows sample analytics. In production, connect to your database for real historical data.")
    
    # Simulate historical data
    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='D')
    churn_rates = np.random.normal(0.15, 0.05, len(dates))
    churn_rates = np.clip(churn_rates, 0.05, 0.35)
    
    predictions_made = np.random.poisson(50, len(dates))
    
    historical_df = pd.DataFrame({
        'date': dates,
        'churn_rate': churn_rates,
        'predictions_made': predictions_made,
        'high_risk_customers': np.random.poisson(15, len(dates)),
        'retention_actions': np.random.poisson(10, len(dates))
    })
    
    # Key metrics
    st.subheader("🎯 Key Performance Indicators")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_churn_rate = historical_df['churn_rate'].mean()
        st.metric("Average Churn Rate", f"{avg_churn_rate:.1%}", 
                 delta=f"{(avg_churn_rate - 0.15):.1%}")
    
    with col2:
        total_predictions = historical_df['predictions_made'].sum()
        st.metric("Total Predictions", f"{total_predictions:,}")
    
    with col3:
        total_high_risk = historical_df['high_risk_customers'].sum()
        st.metric("High Risk Identified", f"{total_high_risk:,}")
    
    with col4:
        total_actions = historical_df['retention_actions'].sum()
        st.metric("Retention Actions", f"{total_actions:,}")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Churn rate trend
        fig = px.line(historical_df, x='date', y='churn_rate', 
                     title="Daily Churn Rate Trend")
        fig.update_traces(line_color='#dc3545')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Predictions made
        fig = px.bar(historical_df.tail(30), x='date', y='predictions_made',
                    title="Predictions Made (Last 30 Days)")
        fig.update_traces(marker_color='#1f77b4')
        st.plotly_chart(fig, use_container_width=True)
    
    # Risk analysis
    st.subheader("⚠️ Risk Analysis")
    
    # Simulate current customer base risk distribution
    risk_data = {
        'Risk Level': ['Low', 'Medium', 'High'],
        'Count': [1500, 800, 400],
        'Percentage': [55.6, 29.6, 14.8]
    }
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.pie(risk_data, values='Count', names='Risk Level',
                    title="Current Customer Risk Distribution",
                    color_discrete_map={'High': '#dc3545', 'Medium': '#ffc107', 'Low': '#28a745'})
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.bar(risk_data, x='Risk Level', y='Count',
                    title="Customer Count by Risk Level",
                    color='Risk Level',
                    color_discrete_map={'High': '#dc3545', 'Medium': '#ffc107', 'Low': '#28a745'})
        st.plotly_chart(fig, use_container_width=True)
    
    # Monthly summary
    st.subheader("📅 Monthly Summary")
    monthly_data = historical_df.groupby(historical_df['date'].dt.to_period('M')).agg({
        'churn_rate': 'mean',
        'predictions_made': 'sum',
        'high_risk_customers': 'sum',
        'retention_actions': 'sum'
    }).reset_index()
    monthly_data['date'] = monthly_data['date'].astype(str)
    
    st.dataframe(monthly_data, use_container_width=True)

def model_info_page(dashboard):
    """Model information page"""
    st.header("⚙️ Model Information & Configuration")
    
    # Get model info from API
    try:
        response = requests.get(f"{dashboard.api_url}/model_info", timeout=5)
        if response.status_code == 200:
            model_info = response.json()
            
            # Model overview
            st.subheader("🤖 Model Overview")
            col1, col2 = st.columns(2)
            
            with col1:
                st.info(f"**Model Type:** {model_info.get('model_type', 'Unknown')}")
                st.info(f"**Features:** {model_info.get('feature_count', 'Unknown')}")
                st.info(f"**Training Date:** {model_info.get('training_date', 'Unknown')}")
                
                if model_info.get('demo_mode'):
                    st.warning("⚠️ **Demo Mode Active** - Train model for production use")
                else:
                    st.success("✅ **Production Mode** - Using trained model")
            
            with col2:
                # Performance metrics
                metrics = model_info.get('performance_metrics', {})
                if metrics:
                    st.subheader("📊 Model Performance")
                    
                    for metric, value in metrics.items():
                        if isinstance(value, (int, float)):
                            st.metric(metric.replace('_', ' ').title(), f"{value:.3f}")
            
            # Feature importance (simulated for demo)
            st.subheader("🎯 Feature Importance")
            if model_info.get('training_features'):
                features = model_info['training_features']
                # Simulate importance scores
                importance_scores = np.random.random(len(features))
                importance_scores = importance_scores / importance_scores.sum()
                
                feature_df = pd.DataFrame({
                    'Feature': features,
                    'Importance': importance_scores
                }).sort_values('Importance', ascending=True)
                
                fig = px.bar(feature_df.tail(10), x='Importance', y='Feature', 
                           orientation='h', title="Top 10 Most Important Features")
                st.plotly_chart(fig, use_container_width=True)
            
            # API endpoints
            st.subheader("🔗 API Endpoints")
            endpoints_info = """
            - `GET /` - API information and status
            - `GET /health` - Health check endpoint  
            - `GET /model_info` - Model information and metrics
            - `GET /sample` - Get sample input data
            - `POST /predict` - Single customer prediction
            - `POST /predict_batch` - Batch customer predictions
            """
            st.markdown(endpoints_info)
            
            # Configuration
            st.subheader("⚙️ Configuration")
            st.code(f"""
API Base URL: {dashboard.api_url}
Model Mode: {'Demo' if model_info.get('demo_mode') else 'Production'}
Features: {model_info.get('feature_count', 'Unknown')}
Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            """)
            
        else:
            st.error("❌ Failed to get model information from API")
            
    except Exception as e:
        st.error(f"❌ Error connecting to API: {str(e)}")

if __name__ == "__main__":
    main()
