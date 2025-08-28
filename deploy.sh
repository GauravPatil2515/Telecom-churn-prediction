#!/bin/bash

echo "🚀 Deploying Telecom Churn Prediction API"
echo "=========================================="

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "❌ Docker is not installed. Please install Docker first."
    exit 1
fi

# Check if Docker Compose is installed
if ! command -v docker-compose &> /dev/null; then
    echo "❌ Docker Compose is not installed. Please install Docker Compose first."
    exit 1
fi

echo "📦 Building Docker image..."
docker-compose build

echo "🚀 Starting services..."
docker-compose up -d

echo "⏳ Waiting for services to be ready..."
sleep 30

echo "🔍 Checking service health..."
curl -f http://localhost:5000/health || {
    echo "❌ Health check failed"
    docker-compose logs churn-prediction-api
    exit 1
}

echo "✅ Deployment successful!"
echo "🌐 API is available at: http://localhost:5000"
echo "📊 API documentation: http://localhost:5000"
echo "💊 Health check: http://localhost:5000/health"
echo "📋 Sample data: http://localhost:5000/sample"

echo ""
echo "📱 Test the API with:"
echo "curl http://localhost:5000/health"
echo ""
echo "🛑 To stop the services:"
echo "docker-compose down"
