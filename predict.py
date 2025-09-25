#!/usr/bin/env python3
"""Hotel Sales Prediction Script"""

import os
import sys
import pandas as pd
import numpy as np
import argparse
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessor import HotelDataPreprocessor
from ann_model import HotelSalesANN

class HotelSalesPredictor:
    """Hotel sales prediction interface."""
    
    def __init__(self, model_path='models/hotel_sales_ann.h5', 
                 preprocessor_path='models/preprocessor.joblib'):
        """Initialize the predictor with trained model and preprocessor."""
        self.model_path = model_path
        self.preprocessor_path = preprocessor_path
        self.model = None
        self.preprocessor = None
        
        self.load_model_and_preprocessor()
    
    def load_model_and_preprocessor(self):
        """Load the trained model and preprocessor."""
        
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}. Please train the model first.")
        
        if not os.path.exists(self.preprocessor_path):
            raise FileNotFoundError(f"Preprocessor not found at {self.preprocessor_path}. Please train the model first.")
        
        # Load model
        print("Loading trained model...")
        self.model = HotelSalesANN()
        self.model.load_model(self.model_path)
        
        # Load preprocessor
        print("Loading preprocessor...")
        self.preprocessor = HotelDataPreprocessor()
        self.preprocessor.load_preprocessor(self.preprocessor_path)
        
        print("Model and preprocessor loaded successfully!")
    
    def create_prediction_data(self, target_date, historical_data=None):
        """Create input data for prediction based on target date and historical context."""
        
        if isinstance(target_date, str):
            target_date = pd.to_datetime(target_date)
        
        # If no historical data provided, create synthetic recent history
        if historical_data is None:
            historical_data = self.generate_synthetic_history(target_date)
        
        # Create prediction row
        prediction_row = {
            'date': target_date,
            'day_of_week': target_date.weekday(),
            'month': target_date.month,
            'day_of_year': target_date.timetuple().tm_yday,
            'is_weekend': 1 if target_date.weekday() >= 5 else 0,
        }
        
        # Add some reasonable defaults based on date patterns
        # These would ideally come from recent historical data
        seasonal_factor = 1 + 0.3 * np.sin(2 * np.pi * prediction_row['day_of_year'] / 365.25)
        weekend_factor = 1.4 if prediction_row['is_weekend'] else 1.0
        
        # Estimate base values (these are approximations)
        base_occupancy = 0.65 * seasonal_factor * weekend_factor
        base_adr = 120 * seasonal_factor
        base_revenue = base_occupancy * 200 * base_adr  # Assuming 200 room capacity
        
        # Calculate days since start (assuming start date is 2020-01-01)
        start_date = pd.to_datetime('2020-01-01')
        days_since_start = (target_date - start_date).days
        
        prediction_row.update({
            'occupancy_rate': min(0.95, max(0.3, base_occupancy)),
            'rooms_sold': int(base_occupancy * 200),
            'adr': base_adr,
            'revenue': base_revenue,
            'business_segment_pct': 0.4 + 0.2 * (1 - prediction_row['is_weekend']),
            'leisure_segment_pct': 0.6 - (0.4 + 0.2 * (1 - prediction_row['is_weekend'])),
            'weather_score': 70 + 20 * seasonal_factor,
            'competitor_adr': base_adr * 0.95,
            'seasonal_factor': seasonal_factor,
            'holiday_factor': self.get_holiday_factor(target_date),
            'days_since_start': days_since_start,
            'revenue_per_available_room': base_revenue / 200,  # Assuming 200 total rooms
            # Previous day estimates (these would be from historical data in practice)
            'prev_day_occupancy': min(0.95, max(0.3, base_occupancy * 0.95)),
            'prev_day_adr': base_adr * 0.98,
            'prev_day_revenue': base_revenue * 0.95,
            # 7-day averages (estimates)
            'avg_7day_occupancy': min(0.95, max(0.3, base_occupancy * 0.97)),
            'avg_7day_adr': base_adr * 0.99,
            'avg_7day_revenue': base_revenue * 0.97
        })
        
        # Create DataFrame
        df = pd.DataFrame([prediction_row])
        
        # If we have historical data, append it for lagged features
        if historical_data is not None and len(historical_data) > 0:
            # Combine historical data with prediction row
            combined_df = pd.concat([historical_data, df], ignore_index=True)
            combined_df = combined_df.sort_values('date').reset_index(drop=True)
            
            # Return only the last row (our prediction target) after feature engineering
            return combined_df
        
        return df
    
    def generate_synthetic_history(self, target_date, days_back=60):
        """Generate synthetic historical data for context."""
        
        history_data = []
        
        for i in range(days_back, 0, -1):
            date = target_date - timedelta(days=i)
            
            # Generate synthetic values based on patterns
            day_of_week = date.weekday()
            month = date.month
            day_of_year = date.timetuple().tm_yday
            is_weekend = 1 if day_of_week >= 5 else 0
            
            seasonal_factor = 1 + 0.3 * np.sin(2 * np.pi * day_of_year / 365.25)
            weekend_factor = 1.4 if is_weekend else 1.0
            
            base_occupancy = 0.65 * seasonal_factor * weekend_factor
            base_occupancy = min(0.95, max(0.3, base_occupancy + np.random.normal(0, 0.1)))
            
            base_adr = 120 * seasonal_factor * (1 + np.random.normal(0, 0.1))
            rooms_sold = int(base_occupancy * 200)
            revenue = rooms_sold * base_adr
            
            # Calculate days since start
            start_date = pd.to_datetime('2020-01-01')
            days_since_start = (date - start_date).days
            
            history_data.append({
                'date': date,
                'day_of_week': day_of_week,
                'month': month,
                'day_of_year': day_of_year,
                'is_weekend': is_weekend,
                'occupancy_rate': base_occupancy,
                'rooms_sold': rooms_sold,
                'adr': base_adr,
                'revenue': revenue,
                'business_segment_pct': 0.4 + 0.2 * (1 - is_weekend),
                'leisure_segment_pct': 0.6 - (0.4 + 0.2 * (1 - is_weekend)),
                'weather_score': 70 + 20 * seasonal_factor + np.random.normal(0, 5),
                'competitor_adr': base_adr * 0.95,
                'seasonal_factor': seasonal_factor,
                'holiday_factor': self.get_holiday_factor(date),
                'days_since_start': days_since_start,
                'revenue_per_available_room': revenue / 200,
                # These will be calculated properly by create_lagged_features
                'prev_day_occupancy': 0,
                'prev_day_adr': 0,
                'prev_day_revenue': 0,
                'avg_7day_occupancy': 0,
                'avg_7day_adr': 0,
                'avg_7day_revenue': 0
            })
        
        return pd.DataFrame(history_data)
    
    def get_holiday_factor(self, date):
        """Get holiday factor for a given date."""
        month = date.month
        day = date.day
        
        # Holiday effects
        if (month == 12 and day >= 20) or (month == 1 and day <= 5):
            return 1.8  # Christmas/New Year
        elif month in [7, 8]:
            return 1.5  # Summer vacation
        elif month == 11 and 20 <= day <= 30:
            return 1.3  # Thanksgiving period
        else:
            return 1.0
    
    def predict_single_date(self, target_date, historical_data=None):
        """Predict hotel sales for a single date."""
        
        # Ensure target_date is a datetime object
        if isinstance(target_date, str):
            target_date = pd.to_datetime(target_date)
        
        # Create prediction data
        df = self.create_prediction_data(target_date, historical_data)
        
        # Get the last row (our target) after preprocessing
        df_processed = self.preprocessor.create_features(df)
        df_processed = self.preprocessor.create_lagged_features(df_processed)
        
        # Get the target row and ensure all required features are present
        target_row = df_processed.iloc[-1:].copy()
        
        # Ensure all required feature columns exist, fill missing ones with 0
        for col in self.preprocessor.feature_columns:
            if col not in target_row.columns:
                target_row[col] = 0
        
        # Select only the required features in the correct order
        target_row = target_row[self.preprocessor.feature_columns].fillna(0)
        
        # Scale features
        X_scaled = self.preprocessor.scaler.transform(target_row)
        
        # Make prediction
        y_pred_scaled = self.model.predict(X_scaled)
        
        # Inverse transform prediction
        y_pred = self.preprocessor.inverse_transform_target(y_pred_scaled)[0]
        
        # Get additional context
        target_info = df.iloc[-1]
        
        result = {
            'date': pd.to_datetime(target_date),  # Ensure it's always a datetime object
            'predicted_revenue': float(y_pred),  # Ensure it's a Python float, not numpy
            'day_of_week': int(target_info['day_of_week']),
            'is_weekend': bool(target_info['is_weekend']),
            'month': int(target_info['month']),
            'seasonal_factor': float(target_info.get('seasonal_factor', 1.0)),
            'holiday_factor': float(target_info.get('holiday_factor', 1.0))
        }
        
        return result
    
    def predict_date_range(self, start_date, end_date, historical_data=None):
        """Predict hotel sales for a range of dates."""
        
        if isinstance(start_date, str):
            start_date = pd.to_datetime(start_date)
        if isinstance(end_date, str):
            end_date = pd.to_datetime(end_date)
        
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        predictions = []
        
        for date in date_range:
            try:
                result = self.predict_single_date(date, historical_data)
                predictions.append(result)
            except Exception as e:
                print(f"Error predicting for {date}: {e}")
                continue
        
        return predictions

def main():
    """Main function for command-line interface."""
    
    parser = argparse.ArgumentParser(description='Predict hotel sales using trained ANN model')
    parser.add_argument('--date', type=str, help='Date to predict (YYYY-MM-DD format)')
    parser.add_argument('--start-date', type=str, help='Start date for range prediction')
    parser.add_argument('--end-date', type=str, help='End date for range prediction')
    parser.add_argument('--model-path', type=str, default='models/hotel_sales_ann.h5',
                       help='Path to trained model')
    parser.add_argument('--preprocessor-path', type=str, default='models/preprocessor.joblib',
                       help='Path to fitted preprocessor')
    
    args = parser.parse_args()
    
    try:
        # Initialize predictor
        predictor = HotelSalesPredictor(args.model_path, args.preprocessor_path)
        
        if args.date:
            # Single date prediction
            result = predictor.predict_single_date(args.date)
            
            print(f"\nPrediction for {result['date'].strftime('%Y-%m-%d')}:")
            print(f"Predicted Revenue: ${result['predicted_revenue']:,.2f}")
            print(f"Day of Week: {['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'][result['day_of_week']]}")
            print(f"Weekend: {'Yes' if result['is_weekend'] else 'No'}")
            print(f"Month: {result['month']}")
            print(f"Seasonal Factor: {result['seasonal_factor']:.2f}")
            print(f"Holiday Factor: {result['holiday_factor']:.2f}")
            
        elif args.start_date and args.end_date:
            # Date range prediction
            predictions = predictor.predict_date_range(args.start_date, args.end_date)
            
            print(f"\nPredictions from {args.start_date} to {args.end_date}:")
            print("-" * 60)
            
            total_revenue = 0
            for pred in predictions:
                print(f"{pred['date'].strftime('%Y-%m-%d')}: ${pred['predicted_revenue']:,.2f}")
                total_revenue += pred['predicted_revenue']
            
            print("-" * 60)
            print(f"Total Predicted Revenue: ${total_revenue:,.2f}")
            print(f"Average Daily Revenue: ${total_revenue/len(predictions):,.2f}")
            
        else:
            # Interactive mode
            print("Hotel Sales Prediction System")
            print("=" * 40)
            
            while True:
                date_input = input("\nEnter date to predict (YYYY-MM-DD) or 'quit' to exit: ")
                
                if date_input.lower() == 'quit':
                    break
                
                try:
                    result = predictor.predict_single_date(date_input)
                    
                    print(f"\nPrediction for {result['date'].strftime('%Y-%m-%d')}:")
                    print(f"Predicted Revenue: ${result['predicted_revenue']:,.2f}")
                    print(f"Day: {['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][result['day_of_week']]}")
                    print(f"Weekend: {'Yes' if result['is_weekend'] else 'No'}")
                    
                except Exception as e:
                    print(f"Error: {e}")
    
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have trained the model first by running: python train_model.py")

if __name__ == "__main__":
    main()
