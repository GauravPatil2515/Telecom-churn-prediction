import requests
import json

# Test the API
base_url = "http://localhost:5000"

print("🧪 Testing Telecom Churn Prediction API")
print("=" * 50)

# Test health check
print("\n1. Testing health check...")
response = requests.get(f"{base_url}/health")
print(f"Status: {response.status_code}")
print(f"Response: {response.json()}")

# Test model info
print("\n2. Testing model info...")
response = requests.get(f"{base_url}/model_info")
print(f"Status: {response.status_code}")
print(f"Response: {json.dumps(response.json(), indent=2)}")

# Test sample data
print("\n3. Getting sample data...")
response = requests.get(f"{base_url}/sample")
sample_data = response.json()["sample_input"]
print(f"Sample data obtained: {list(sample_data.keys())}")

# Test prediction
print("\n4. Testing prediction...")
response = requests.post(f"{base_url}/predict", json=sample_data)
print(f"Status: {response.status_code}")
if response.status_code == 200:
    result = response.json()
    print(f"Churn Probability: {result['churn_probability']:.1%}")
    print(f"Risk Level: {result['risk_level']}")
    print(f"Model Note: {result['model_note']}")
    print("Recommendations:")
    for rec in result['recommendations']:
        print(f"  - {rec}")
else:
    print(f"Error: {response.json()}")

# Test batch prediction
print("\n5. Testing batch prediction...")
batch_data = [sample_data, sample_data]  # Same customer twice
response = requests.post(f"{base_url}/predict_batch", json=batch_data)
print(f"Status: {response.status_code}")
if response.status_code == 200:
    result = response.json()
    print(f"Total customers: {result['total_customers']}")
    print(f"Successful predictions: {result['successful_predictions']}")
else:
    print(f"Error: {response.json()}")

print("\n✅ API testing completed!")
