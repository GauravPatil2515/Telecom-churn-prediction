@echo off
echo 🚀 Deploying Telecom Churn Prediction API
echo ==========================================

REM Check if Docker is installed
docker --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Docker is not installed. Please install Docker first.
    pause
    exit /b 1
)

REM Check if Docker Compose is installed
docker-compose --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Docker Compose is not installed. Please install Docker Compose first.
    pause
    exit /b 1
)

echo 📦 Building Docker image...
docker-compose build

echo 🚀 Starting services...
docker-compose up -d

echo ⏳ Waiting for services to be ready...
timeout /t 30 /nobreak >nul

echo 🔍 Checking service health...
curl -f http://localhost:5000/health
if errorlevel 1 (
    echo ❌ Health check failed
    docker-compose logs churn-prediction-api
    pause
    exit /b 1
)

echo ✅ Deployment successful!
echo 🌐 API is available at: http://localhost:5000
echo 📊 API documentation: http://localhost:5000
echo 💊 Health check: http://localhost:5000/health
echo 📋 Sample data: http://localhost:5000/sample
echo.
echo 📱 Test the API with:
echo curl http://localhost:5000/health
echo.
echo 🛑 To stop the services:
echo docker-compose down
pause
