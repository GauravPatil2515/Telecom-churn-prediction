#!/usr/bin/env python3
"""
Simple API test to verify the churn prediction system works
"""
import requests
import json
import time

def test_api():
    base_url = "http://localhost:5000"
    
    print("🧪 Testing Telecom Churn Prediction API")
    print("=" * 50)
    
    # Test 1: Health check
    try:
        response = requests.get(f"{base_url}/health", timeout=5)
        if response.status_code == 200:
            print("✅ Health check: PASSED")
        else:
            print("❌ Health check: FAILED")
            return False
    except:
        print("❌ API not accessible at http://localhost:5000")
        print("   💡 Start the API with: python src/churn_prediction_backend.py")
        return False
    
    # Test 2: Get sample data
    try:
        response = requests.get(f"{base_url}/sample", timeout=5)
        if response.status_code == 200:
            sample_data = response.json()["sample_input"]
            print("✅ Sample data: PASSED")
        else:
            print("❌ Sample data: FAILED")
            return False
    except Exception as e:
        print(f"❌ Sample data error: {e}")
        return False
    
    # Test 3: Make prediction
    try:
        response = requests.post(f"{base_url}/predict", json=sample_data, timeout=10)
        if response.status_code == 200:
            result = response.json()
            print("✅ Prediction: PASSED")
            print(f"   📊 Churn Probability: {result['churn_probability']:.1%}")
            print(f"   🎯 Risk Level: {result['risk_level']}")
            print(f"   🤖 Mode: {result['model_note']}")
        else:
            error_data = response.json()
            print("❌ Prediction: FAILED")
            print(f"   Error: {error_data.get('message', 'Unknown error')}")
            return False
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return False
    
    print("\n" + "=" * 50)
    print("🎉 All tests PASSED! API is working correctly.")
    print(f"🌐 API: {base_url}")
    print("📊 Ready for production use!")
    return True

if __name__ == "__main__":
    success = test_api()
    exit(0 if success else 1)
