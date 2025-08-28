#!/usr/bin/env python3
"""
🚀 Telecom Churn Prediction System - Quick Start Script

This script helps you start the complete system with a single command.
It starts both the Flask API and Streamlit dashboard.
"""

import subprocess
import sys
import time
import os
import signal
from pathlib import Path

class SystemLauncher:
    def __init__(self):
        self.api_process = None
        self.dashboard_process = None
        self.project_root = Path(__file__).parent

    def check_dependencies(self):
        """Check if required packages are installed"""
        print("🔍 Checking dependencies...")

        required_packages = ['flask', 'streamlit', 'xgboost']
        missing_packages = []

        for package in required_packages:
            try:
                __import__(package.replace('-', '_'))
            except ImportError:
                missing_packages.append(package)

        if missing_packages:
            print(f"❌ Missing packages: {', '.join(missing_packages)}")
            print("   Please run: pip install -r requirements.txt")
            return False

        print("✅ All dependencies found")
        return True

    def check_files(self):
        """Check if required files exist"""
        print("🔍 Checking file structure...")

        required_files = [
            "src/churn_prediction_backend.py",
            "app/streamlit_dashboard.py",
            "requirements.txt"
        ]

        missing_files = []
        for file_path in required_files:
            if not (self.project_root / file_path).exists():
                missing_files.append(file_path)

        if missing_files:
            print(f"❌ Missing files: {', '.join(missing_files)}")
            return False

        print("✅ All required files found")
        return True

    def start_api(self):
        """Start the Flask API"""
        print("🚀 Starting Flask API...")

        try:
            self.api_process = subprocess.Popen([
                sys.executable,
                str(self.project_root / "src" / "churn_prediction_backend.py")
            ], cwd=self.project_root)

            # Wait a moment for API to start
            time.sleep(3)

            # Check if process is still running
            if self.api_process.poll() is None:
                print("✅ API started successfully on http://localhost:5000")
                return True
            else:
                print("❌ API failed to start")
                return False

        except Exception as e:
            print(f"❌ Error starting API: {str(e)}")
            return False

    def start_dashboard(self):
        """Start the Streamlit dashboard"""
        print("🚀 Starting Streamlit Dashboard...")

        try:
            self.dashboard_process = subprocess.Popen([
                "streamlit", "run",
                str(self.project_root / "app" / "streamlit_dashboard.py"),
                "--server.port", "8501",
                "--server.address", "0.0.0.0"
            ], cwd=self.project_root)

            # Wait a moment for dashboard to start
            time.sleep(5)

            # Check if process is still running
            if self.dashboard_process.poll() is None:
                print("✅ Dashboard started successfully on http://localhost:8501")
                return True
            else:
                print("❌ Dashboard failed to start")
                return False

        except Exception as e:
            print(f"❌ Error starting dashboard: {str(e)}")
            return False

    def wait_for_services(self):
        """Wait for user input and handle shutdown"""
        print("\n" + "="*60)
        print("🎉 System Started Successfully!")
        print("="*60)
        print("🌐 Access your application:")
        print("   📊 Dashboard: http://localhost:8501")
        print("   🔧 API: http://localhost:5000")
        print("   📋 API Docs: http://localhost:5000 (root endpoint)")
        print("\n📝 Useful commands:")
        print("   🔍 Test API: python test_system.py")
        print("   📊 View notebook: jupyter notebook notebooks/")
        print("\n⏹️  Press Ctrl+C to stop all services")
        print("="*60)

        try:
            # Keep running until user interrupts
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n🛑 Shutting down services...")
            self.stop_services()
            print("✅ All services stopped. Goodbye!")

    def stop_services(self):
        """Stop all running services"""
        if self.api_process and self.api_process.poll() is None:
            print("🛑 Stopping API...")
            self.api_process.terminate()
            try:
                self.api_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.api_process.kill()

        if self.dashboard_process and self.dashboard_process.poll() is None:
            print("🛑 Stopping Dashboard...")
            self.dashboard_process.terminate()
            try:
                self.dashboard_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.dashboard_process.kill()

    def run(self):
        """Main launcher function"""
        print("🚀 Telecom Churn Prediction System Launcher")
        print("="*60)

        # Change to project directory
        os.chdir(self.project_root)

        # Run checks
        if not self.check_files():
            return False

        if not self.check_dependencies():
            return False

        # Start services
        if not self.start_api():
            return False

        if not self.start_dashboard():
            self.stop_services()
            return False

        # Wait for user
        self.wait_for_services()

        return True

def main():
    """Main function"""
    launcher = SystemLauncher()

    try:
        success = launcher.run()
        return 0 if success else 1
    except Exception as e:
        print(f"❌ Unexpected error: {str(e)}")
        launcher.stop_services()
        return 1

if __name__ == "__main__":
    # Handle graceful shutdown
    def signal_handler(signum, frame):
        print("\n🛑 Received shutdown signal...")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    sys.exit(main())
