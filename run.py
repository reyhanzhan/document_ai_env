#!/usr/bin/env python3
"""
Main script to run the AI Document Processor
"""

import os
import sys
import webbrowser
import threading

def main():
    print("🚀 Starting AI Document Processor...")
    print("=====================================")
    
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('uploads', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    
    # Check if models exist, if not train them
    if not os.path.exists('models/document_classifier.pkl'):
        print("📊 Training AI models...")
        try:
            from data_preparation import train_classifier
            train_classifier()
            print("✅ Model training completed!")
        except Exception as e:
            print(f"❌ Error training model: {e}")
            print("Trying to continue with existing models...")
    else:
        print("✅ Pre-trained models found!")
    
    print("🌐 Starting web server...")
    print("📧 Access the application at: http://localhost:5000")
    print("🛑 Press Ctrl+C to stop the server")
    print("\n")
    
    # Open browser automatically after 3 seconds
    def open_browser():
        webbrowser.open('http://localhost:5000')
    
    threading.Timer(3, open_browser).start()
    
    # Run the Flask app
    from app import app
    app.run(debug=True, host='0.0.0.0', port=5000)

if __name__ == '__main__':
    main()