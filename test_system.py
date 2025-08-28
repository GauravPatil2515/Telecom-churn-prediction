#!/usr/bin/env python3
"""
🧪 Telecom Churn Prediction System - Integration Test

This script tests the complete system integration after reorganization.
Tests API endpoints, dashboard components, and model functionality.
"""

import requests
import json
import time
import subprocess
import sys
import os
from pathlib import Path

class SystemTester:
    def __init__(self):
        self.base_url = "http://localhost:5000"
        self.api_process = None
        self.dashboard_process = None

    def test_api_endpoints(self):
        """Test all API endpoints"""
        print("🔍 Testing API Endpoints...")

        endpoints = [
            ("GET", "/", "API root"),
            ("GET", "/health", "Health check"),
            ("GET", "/model_info", "Model information"),
            ("GET", "/sample", "Sample data")
        ]

        for method, endpoint, description in endpoints:
            try:
                if method == "GET":
                    response = requests.get(f"{self.base_url}{endpoint}", timeout=5)
                else:
                    response = requests.post(f"{self.base_url}{endpoint}", timeout=5)

                if response.status_code == 200:
                    print(f"  ✅ {description}: {response.status_code}")
                else:
                    print(f"  ❌ {description}: {response.status_code}")
                    return False
            except Exception as e:
                print(f"  ❌ {description}: Connection failed - {str(e)}")
                return False

        return True

    def test_prediction_endpoint(self):
        """Test prediction functionality"""
        print("🔍 Testing Prediction Endpoint...")

        # Sample customer data
        test_customer = {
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

        try:
            response = requests.post(
                f"{self.base_url}/predict",
                json=test_customer,
                timeout=10
            )

            if response.status_code == 200:
                result = response.json()
                required_keys = ['churn_probability', 'risk_level', 'prediction']

                if all(key in result for key in required_keys):
                    print("  ✅ Prediction successful")
                    print(f"     Churn Probability: {result['churn_probability']:.1%}")
                    print(f"     Risk Level: {result['risk_level']}")
                    return True
                else:
                    print(f"  ❌ Missing keys in response: {result.keys()}")
                    return False
            else:
                print(f"  ❌ Prediction failed: {response.status_code}")
                return False

        except Exception as e:
            print(f"  ❌ Prediction error: {str(e)}")
            return False

    def test_file_structure(self):
        """Test that all files are in correct locations"""
        print("🔍 Testing File Structure...")

        required_files = {
            "notebooks/XGBoost_Telecom_Churn_Prediction_System.ipynb": "Main notebook",
            "src/churn_prediction_backend.py": "Flask API",
            "src/train_model.py": "Training script",
            "app/streamlit_dashboard.py": "Dashboard",
            "reports/Final_Report.md": "Final report",
            "requirements.txt": "Dependencies",
            "README.md": "Documentation"
        }

        all_present = True
        for file_path, description in required_files.items():
            if os.path.exists(file_path):
                print(f"  ✅ {description}: {file_path}")
            else:
                print(f"  ❌ Missing {description}: {file_path}")
                all_present = False

        return all_present

    def test_dependencies(self):
        """Test that all required packages are available"""
        print("🔍 Testing Dependencies...")

        required_packages = [
            'flask', 'xgboost', 'pandas', 'numpy', 'scikit-learn',
            'streamlit', 'plotly', 'shap', 'requests'
        ]

        missing_packages = []
        for package in required_packages:
            try:
                __import__(package.replace('-', '_'))
                print(f"  ✅ {package}")
            except ImportError:
                print(f"  ❌ {package}")
                missing_packages.append(package)

        if missing_packages:
            print(f"  📦 Missing packages: {', '.join(missing_packages)}")
            print("     Run: pip install -r requirements.txt")
            return False

        return True

    def run_full_test(self):
        """Run complete system test"""
        print("🚀 Starting Telecom Churn Prediction System Test")
        print("=" * 60)

        tests = [
            ("File Structure", self.test_file_structure),
            ("Dependencies", self.test_dependencies),
            ("API Endpoints", self.test_api_endpoints),
            ("Prediction", self.test_prediction_endpoint)
        ]

        results = []
        for test_name, test_func in tests:
            print(f"\n📋 {test_name}")
            print("-" * 30)
            result = test_func()
            results.append((test_name, result))

        print("\n" + "=" * 60)
        print("📊 Test Results Summary:")
        print("-" * 30)

        all_passed = True
        for test_name, result in results:
            status = "✅ PASSED" if result else "❌ FAILED"
            print(f"{status} {test_name}")
            if not result:
                all_passed = False

        print("\n" + "=" * 60)
        if all_passed:
            print("🎉 All tests passed! System is ready for use.")
            print("🌐 Access your application:")
            print("   API: http://localhost:5000")
            print("   Dashboard: http://localhost:8501")
        else:
            print("⚠️  Some tests failed. Please check the issues above.")
            print("💡 Common solutions:")
            print("   1. Install dependencies: pip install -r requirements.txt")
            print("   2. Start API: python src/churn_prediction_backend.py")
            print("   3. Start Dashboard: streamlit run app/streamlit_dashboard.py")

        return all_passed

def main():
    """Main test function"""
    # Change to project directory
    project_dir = Path(__file__).parent / "telecom-churn-prediction"
    if project_dir.exists():
        os.chdir(project_dir)
        print(f"📁 Changed to project directory: {project_dir}")
    else:
        print("⚠️  Project directory not found, testing from current location")

    # Run tests
    tester = SystemTester()
    success = tester.run_full_test()

    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())
