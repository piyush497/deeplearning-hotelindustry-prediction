#!/usr/bin/env python3
"""Flask Web Application for Hotel Sales Prediction"""

import os
import sys
from flask import Flask, render_template, request, jsonify, flash, redirect, url_for
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import plotly.graph_objs as go
import plotly.express as px
from plotly.utils import PlotlyJSONEncoder

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from predict import HotelSalesPredictor

app = Flask(__name__)
app.secret_key = 'hotel_sales_prediction_secret_key'

# Global predictor instance
predictor = None

def initialize_predictor():
    """Initialize the predictor if models are available."""
    global predictor
    
    model_path = 'models/hotel_sales_ann.h5'
    preprocessor_path = 'models/preprocessor.joblib'
    
    if os.path.exists(model_path) and os.path.exists(preprocessor_path):
        try:
            predictor = HotelSalesPredictor(model_path, preprocessor_path)
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    return False

@app.route('/')
def index():
    """Main page."""
    model_available = predictor is not None
    return render_template('index.html', model_available=model_available)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """Prediction page."""
    if predictor is None:
        flash('Model not available. Please train the model first.', 'error')
        return redirect(url_for('index'))
    
    # Calculate default dates for the form
    tomorrow = (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')
    day_after_tomorrow = (datetime.now() + timedelta(days=2)).strftime('%Y-%m-%d')
    next_week = (datetime.now() + timedelta(days=7)).strftime('%Y-%m-%d')
    
    if request.method == 'POST':
        try:
            # Get form data
            prediction_type = request.form.get('prediction_type', 'single')
            
            if prediction_type == 'single':
                date_str = request.form.get('date')
                if not date_str:
                    flash('Please select a date.', 'error')
                    return render_template('predict.html', 
                                         tomorrow=tomorrow, 
                                         day_after_tomorrow=day_after_tomorrow, 
                                         next_week=next_week)
                
                # Make prediction
                result = predictor.predict_single_date(date_str)
                
                return render_template('predict.html', 
                                     prediction_result=result,
                                     prediction_type='single',
                                     tomorrow=tomorrow, 
                                     day_after_tomorrow=day_after_tomorrow, 
                                     next_week=next_week)
            
            elif prediction_type == 'range':
                start_date = request.form.get('start_date')
                end_date = request.form.get('end_date')
                
                if not start_date or not end_date:
                    flash('Please select both start and end dates.', 'error')
                    return render_template('predict.html',
                                         tomorrow=tomorrow, 
                                         day_after_tomorrow=day_after_tomorrow, 
                                         next_week=next_week)
                
                # Validate date range
                start_dt = pd.to_datetime(start_date)
                end_dt = pd.to_datetime(end_date)
                
                if (end_dt - start_dt).days > 365:
                    flash('Date range cannot exceed 365 days.', 'error')
                    return render_template('predict.html',
                                         tomorrow=tomorrow, 
                                         day_after_tomorrow=day_after_tomorrow, 
                                         next_week=next_week)
                
                # Make predictions
                predictions = predictor.predict_date_range(start_date, end_date)
                
                # Create visualization
                chart_json = create_prediction_chart(predictions)
                
                return render_template('predict.html',
                                     predictions=predictions,
                                     prediction_type='range',
                                     chart_json=chart_json,
                                     tomorrow=tomorrow, 
                                     day_after_tomorrow=day_after_tomorrow, 
                                     next_week=next_week)
        
        except Exception as e:
            flash(f'Prediction error: {str(e)}', 'error')
            return render_template('predict.html',
                                 tomorrow=tomorrow, 
                                 day_after_tomorrow=day_after_tomorrow, 
                                 next_week=next_week)
    
    return render_template('predict.html',
                         tomorrow=tomorrow, 
                         day_after_tomorrow=day_after_tomorrow, 
                         next_week=next_week)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions."""
    if predictor is None:
        return jsonify({'error': 'Model not available'}), 400
    
    try:
        data = request.get_json()
        
        if 'date' in data:
            # Single date prediction
            result = predictor.predict_single_date(data['date'])
            return jsonify({
                'success': True,
                'prediction': {
                    'date': result['date'].strftime('%Y-%m-%d'),
                    'predicted_revenue': float(result['predicted_revenue']),
                    'day_of_week': int(result['day_of_week']),
                    'is_weekend': bool(result['is_weekend']),
                    'month': int(result['month'])
                }
            })
        
        elif 'start_date' in data and 'end_date' in data:
            # Date range prediction
            predictions = predictor.predict_date_range(data['start_date'], data['end_date'])
            
            results = []
            for pred in predictions:
                results.append({
                    'date': pred['date'].strftime('%Y-%m-%d'),
                    'predicted_revenue': float(pred['predicted_revenue']),
                    'day_of_week': int(pred['day_of_week']),
                    'is_weekend': bool(pred['is_weekend']),
                    'month': int(pred['month'])
                })
            
            return jsonify({
                'success': True,
                'predictions': results,
                'total_revenue': sum(r['predicted_revenue'] for r in results),
                'average_daily_revenue': sum(r['predicted_revenue'] for r in results) / len(results)
            })
        
        else:
            return jsonify({'error': 'Invalid request data'}), 400
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/train')
def train_page():
    """Training page."""
    return render_template('train.html')

@app.route('/api/train', methods=['POST'])
def api_train():
    """API endpoint to trigger model training."""
    try:
        # Import training function
        from train_model import train_hotel_sales_model
        
        # Get training configuration from request
        config = request.get_json() or {}
        
        # Train the model
        model, preprocessor, metrics = train_hotel_sales_model(config)
        
        # Reinitialize predictor with new model
        global predictor
        initialize_predictor()
        
        return jsonify({
            'success': True,
            'metrics': {
                'mae': float(metrics['mae']),
                'rmse': float(metrics['rmse']),
                'r2': float(metrics['r2']),
                'mape': float(metrics['mape'])
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/analytics')
def analytics():
    """Analytics and visualization page."""
    if predictor is None:
        flash('Model not available. Please train the model first.', 'error')
        return redirect(url_for('index'))
    
    # Load sample data for analytics
    try:
        df = pd.read_csv('data/hotel_sales_data.csv')
        df['date'] = pd.to_datetime(df['date'])
        
        # Create various charts
        charts = create_analytics_charts(df)
        
        return render_template('analytics.html', charts=charts)
    
    except Exception as e:
        flash(f'Error loading analytics: {str(e)}', 'error')
        return redirect(url_for('index'))

def create_prediction_chart(predictions):
    """Create a chart for prediction results."""
    dates = [pred['date'].strftime('%Y-%m-%d') for pred in predictions]
    revenues = [pred['predicted_revenue'] for pred in predictions]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=revenues,
        mode='lines+markers',
        name='Predicted Revenue',
        line=dict(color='#2E86AB', width=3),
        marker=dict(size=6)
    ))
    
    fig.update_layout(
        title='Hotel Revenue Predictions',
        xaxis_title='Date',
        yaxis_title='Revenue ($)',
        hovermode='x unified',
        template='plotly_white',
        height=400
    )
    
    return json.dumps(fig, cls=PlotlyJSONEncoder)

def create_analytics_charts(df):
    """Create analytics charts from historical data."""
    charts = {}
    
    # Revenue trend over time
    fig1 = px.line(df, x='date', y='revenue', 
                   title='Historical Revenue Trend',
                   template='plotly_white')
    fig1.update_layout(height=400)
    charts['revenue_trend'] = json.dumps(fig1, cls=PlotlyJSONEncoder)
    
    # Occupancy rate distribution
    fig2 = px.histogram(df, x='occupancy_rate', nbins=30,
                        title='Occupancy Rate Distribution',
                        template='plotly_white')
    fig2.update_layout(height=400)
    charts['occupancy_dist'] = json.dumps(fig2, cls=PlotlyJSONEncoder)
    
    # Revenue by day of week
    df['day_name'] = df['date'].dt.day_name()
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    daily_revenue = df.groupby('day_name')['revenue'].mean().reindex(day_order)
    
    fig3 = px.bar(x=daily_revenue.index, y=daily_revenue.values,
                  title='Average Revenue by Day of Week',
                  template='plotly_white')
    fig3.update_layout(height=400)
    charts['daily_revenue'] = json.dumps(fig3, cls=PlotlyJSONEncoder)
    
    # Monthly seasonality
    monthly_revenue = df.groupby('month')['revenue'].mean()
    
    fig4 = px.line(x=monthly_revenue.index, y=monthly_revenue.values,
                   title='Monthly Revenue Seasonality',
                   template='plotly_white')
    fig4.update_layout(height=400)
    charts['monthly_seasonality'] = json.dumps(fig4, cls=PlotlyJSONEncoder)
    
    return charts

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return render_template('error.html', error_code=404, error_message='Page not found'), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return render_template('error.html', error_code=500, error_message='Internal server error'), 500

if __name__ == '__main__':
    # Initialize predictor
    model_loaded = initialize_predictor()
    
    if model_loaded:
        print("Model loaded successfully!")
    else:
        print("Model not found. You can train a new model using the web interface.")
    
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000)
