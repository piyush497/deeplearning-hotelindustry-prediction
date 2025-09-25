#!/usr/bin/env python3
"""Test script for Hotel Sales Prediction System"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def test_data_generation():
    """Test dataset generation."""
    print("=" * 60)
    print("TESTING DATA GENERATION")
    print("=" * 60)
    
    try:
        from data.generate_dataset import generate_hotel_sales_data
        
        # Generate small test dataset
        df = generate_hotel_sales_data(
            start_date='2023-01-01', 
            end_date='2023-01-31'
        )
        
        print(f"✓ Dataset generated successfully")
        print(f"  - Shape: {df.shape}")
        print(f"  - Date range: {df['date'].min()} to {df['date'].max()}")
        print(f"  - Average revenue: ${df['revenue'].mean():.2f}")
        
        return True
        
    except Exception as e:
        print(f"✗ Data generation failed: {e}")
        return False

def test_preprocessing():
    """Test data preprocessing."""
    print("\n" + "=" * 60)
    print("TESTING DATA PREPROCESSING")
    print("=" * 60)
    
    try:
        from data_preprocessor import HotelDataPreprocessor
        
        # Load sample data
        if os.path.exists('data/hotel_sales_data.csv'):
            df = pd.read_csv('data/hotel_sales_data.csv')
        else:
            print("✗ Dataset not found. Run data generation first.")
            return False
        
        # Test preprocessing
        preprocessor = HotelDataPreprocessor()
        data_splits = preprocessor.fit_transform(df.head(100))  # Use small sample
        
        print(f"✓ Preprocessing completed successfully")
        print(f"  - Training samples: {data_splits['X_train'].shape[0]}")
        print(f"  - Test samples: {data_splits['X_test'].shape[0]}")
        print(f"  - Features: {data_splits['X_train'].shape[1]}")
        
        return True
        
    except Exception as e:
        print(f"✗ Preprocessing failed: {e}")
        return False

def test_model_prediction():
    """Test model predictions."""
    print("\n" + "=" * 60)
    print("TESTING MODEL PREDICTIONS")
    print("=" * 60)
    
    try:
        from predict import HotelSalesPredictor
        
        # Check if model exists
        if not os.path.exists('models/hotel_sales_ann.h5'):
            print("✗ Trained model not found. Train the model first.")
            return False
        
        # Initialize predictor
        predictor = HotelSalesPredictor()
        
        # Test single date prediction
        tomorrow = datetime.now() + timedelta(days=1)
        result = predictor.predict_single_date(tomorrow.strftime('%Y-%m-%d'))
        
        print(f"✓ Single date prediction successful")
        print(f"  - Date: {result['date'].strftime('%Y-%m-%d')}")
        print(f"  - Predicted revenue: ${result['predicted_revenue']:,.2f}")
        
        # Test date range prediction
        start_date = tomorrow
        end_date = tomorrow + timedelta(days=7)
        predictions = predictor.predict_date_range(
            start_date.strftime('%Y-%m-%d'),
            end_date.strftime('%Y-%m-%d')
        )
        
        print(f"✓ Date range prediction successful")
        print(f"  - Predictions: {len(predictions)} days")
        print(f"  - Total revenue: ${sum(p['predicted_revenue'] for p in predictions):,.2f}")
        
        return True
        
    except Exception as e:
        print(f"✗ Model prediction failed: {e}")
        return False

def test_web_interface():
    """Test web interface (if running)."""
    print("\n" + "=" * 60)
    print("TESTING WEB INTERFACE")
    print("=" * 60)
    
    try:
        # Test if web server is running
        response = requests.get('http://localhost:5000', timeout=5)
        
        if response.status_code == 200:
            print("✓ Web interface is accessible")
            
            # Test API endpoint
            api_data = {
                "date": (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')
            }
            
            api_response = requests.post(
                'http://localhost:5000/api/predict',
                json=api_data,
                timeout=10
            )
            
            if api_response.status_code == 200:
                result = api_response.json()
                print("✓ API endpoint working")
                print(f"  - Predicted revenue: ${result['prediction']['predicted_revenue']:,.2f}")
            else:
                print(f"✗ API endpoint failed: {api_response.status_code}")
                return False
            
            return True
        else:
            print(f"✗ Web interface not accessible: {response.status_code}")
            return False
            
    except requests.exceptions.ConnectionError:
        print("⚠ Web interface not running (this is optional)")
        print("  To test web interface, run: python app.py")
        return True
    except Exception as e:
        print(f"✗ Web interface test failed: {e}")
        return False

def test_file_structure():
    """Test project file structure."""
    print("\n" + "=" * 60)
    print("TESTING FILE STRUCTURE")
    print("=" * 60)
    
    required_files = [
        'requirements.txt',
        'README.md',
        'train_model.py',
        'predict.py',
        'app.py',
        'data/generate_dataset.py',
        'src/data_preprocessor.py',
        'src/ann_model.py',
        'templates/base.html',
        'templates/index.html',
        'templates/predict.html'
    ]
    
    missing_files = []
    
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✓ {file_path}")
        else:
            print(f"✗ {file_path}")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\n✗ Missing {len(missing_files)} required files")
        return False
    else:
        print(f"\n✓ All required files present")
        return True

def run_comprehensive_test():
    """Run comprehensive system test."""
    print("HOTEL SALES PREDICTION SYSTEM - COMPREHENSIVE TEST")
    print("=" * 80)
    
    tests = [
        ("File Structure", test_file_structure),
        ("Data Generation", test_data_generation),
        ("Data Preprocessing", test_preprocessing),
        ("Model Predictions", test_model_prediction),
        ("Web Interface", test_web_interface)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"✗ {test_name} failed with exception: {e}")
            results[test_name] = False
    
    # Summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    
    passed = sum(results.values())
    total = len(results)
    
    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{test_name:<20}: {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready for use.")
    else:
        print("⚠ Some tests failed. Please check the issues above.")
    
    return passed == total

if __name__ == "__main__":
    success = run_comprehensive_test()
    
    if success:
        print("\n" + "=" * 80)
        print("NEXT STEPS")
        print("=" * 80)
        print("1. Start the web interface: python app.py")
        print("2. Open browser to: http://localhost:5000")
        print("3. Train model if not already trained")
        print("4. Start making predictions!")
    
    sys.exit(0 if success else 1)
