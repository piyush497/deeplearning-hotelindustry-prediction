#!/usr/bin/env python3
"""Hotel Sales Prediction Model Training Pipeline"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessor import HotelDataPreprocessor
from ann_model import HotelSalesANN

def load_data(data_path='data/hotel_sales_data.csv'):
    """
    Load the hotel sales dataset.
    
    Parameters:
    - data_path: Path to the CSV file
    
    Returns:
    - DataFrame with hotel data
    """
    if not os.path.exists(data_path):
        print(f"Data file not found at {data_path}")
        print("Generating sample data...")
        
        # Generate sample data if file doesn't exist
        from data.generate_dataset import generate_hotel_sales_data
        df = generate_hotel_sales_data()
        df.to_csv(data_path, index=False)
        print(f"Sample data saved to {data_path}")
    else:
        df = pd.read_csv(data_path)
        print(f"Loaded data from {data_path}")
    
    return df

def train_hotel_sales_model(config=None):
    """
    Main training function for hotel sales prediction model.
    
    Parameters:
    - config: Configuration dictionary (optional)
    
    Returns:
    - Trained model and preprocessor
    """
    
    # Default configuration
    default_config = {
        'data_path': 'data/hotel_sales_data.csv',
        'model_save_path': 'models/hotel_sales_ann.h5',
        'preprocessor_save_path': 'models/preprocessor.joblib',
        'test_size': 0.2,
        'validation_split': 0.2,
        'epochs': 100,
        'batch_size': 32,
        'hidden_layers': [128, 64, 32],
        'dropout_rate': 0.3,
        'learning_rate': 0.001,
        'early_stopping': True,
        'patience': 15
    }
    
    if config:
        default_config.update(config)
    
    config = default_config
    
    print("="*60)
    print("HOTEL SALES PREDICTION MODEL TRAINING")
    print("="*60)
    
    # Step 1: Load Data
    print("\n1. Loading data...")
    df = load_data(config['data_path'])
    print(f"Dataset shape: {df.shape}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Average daily revenue: ${df['revenue'].mean():.2f}")
    
    # Step 2: Data Preprocessing
    print("\n2. Preprocessing data...")
    preprocessor = HotelDataPreprocessor()
    
    # Prepare data
    data_splits = preprocessor.fit_transform(
        df, 
        target_col='revenue',
        test_size=config['test_size']
    )
    
    X_train = data_splits['X_train']
    X_test = data_splits['X_test']
    y_train = data_splits['y_train']
    y_test = data_splits['y_test']
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Number of features: {len(data_splits['feature_columns'])}")
    
    # Create validation split from training data
    val_size = int(len(X_train) * config['validation_split'])
    X_val = X_train[-val_size:]
    y_val = y_train[-val_size:]
    X_train = X_train[:-val_size]
    y_train = y_train[:-val_size]
    
    print(f"Final training set shape: {X_train.shape}")
    print(f"Validation set shape: {X_val.shape}")
    
    # Step 3: Build and Train Model
    print("\n3. Building and training ANN model...")
    
    model = HotelSalesANN(
        input_dim=X_train.shape[1],
        hidden_layers=config['hidden_layers'],
        dropout_rate=config['dropout_rate'],
        learning_rate=config['learning_rate']
    )
    
    # Build the model
    model.build_model()
    print("Model architecture:")
    print(model.get_model_summary())
    
    # Train the model
    print("\nStarting training...")
    history = model.train(
        X_train, y_train,
        X_val, y_val,
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        early_stopping=config['early_stopping'],
        patience=config['patience'],
        verbose=1
    )
    
    # Step 4: Evaluate Model
    print("\n4. Evaluating model...")
    
    # Evaluate on test set
    metrics = model.evaluate(X_test, y_test, preprocessor.target_scaler)
    
    print(f"\nTest Set Performance:")
    print(f"MAE: ${metrics['mae']:.2f}")
    print(f"RMSE: ${metrics['rmse']:.2f}")
    print(f"R²: {metrics['r2']:.4f}")
    print(f"MAPE: {metrics['mape']:.2f}%")
    
    # Step 5: Save Model and Preprocessor
    print("\n5. Saving model and preprocessor...")
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Save model
    model.save_model(config['model_save_path'])
    print(f"Model saved to {config['model_save_path']}")
    
    # Save preprocessor
    preprocessor.save_preprocessor(config['preprocessor_save_path'])
    print(f"Preprocessor saved to {config['preprocessor_save_path']}")
    
    # Step 6: Generate Visualizations
    print("\n6. Generating visualizations...")
    
    # Create plots directory
    os.makedirs('plots', exist_ok=True)
    
    # Plot training history
    model.plot_training_history('plots/training_history.png')
    
    # Plot predictions
    model.plot_predictions(
        metrics['true_values'], 
        metrics['predictions'], 
        'plots/predictions_vs_actual.png'
    )
    
    # Feature importance analysis
    if len(data_splits['feature_columns']) <= 50:  # Only for reasonable number of features
        print("\n7. Analyzing feature importance...")
        try:
            importance_df = model.feature_importance_analysis(
                X_test, y_test, data_splits['feature_columns']
            )
            
            # Plot top 20 features
            plt.figure(figsize=(12, 8))
            top_features = importance_df.head(20)
            plt.barh(range(len(top_features)), top_features['importance'])
            plt.yticks(range(len(top_features)), top_features['feature'])
            plt.xlabel('Importance Score')
            plt.title('Top 20 Feature Importance')
            plt.tight_layout()
            plt.savefig('plots/feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            print("Feature importance analysis completed.")
        except Exception as e:
            print(f"Feature importance analysis failed: {e}")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    
    return model, preprocessor, metrics

def main():
    """Main function to run the training pipeline."""
    
    # You can customize the configuration here
    custom_config = {
        'epochs': 150,
        'batch_size': 64,
        'hidden_layers': [256, 128, 64, 32],
        'dropout_rate': 0.2,
        'learning_rate': 0.001,
        'patience': 20
    }
    
    try:
        model, preprocessor, metrics = train_hotel_sales_model(custom_config)
        
        print(f"\nFinal Model Performance:")
        print(f"- Mean Absolute Error: ${metrics['mae']:.2f}")
        print(f"- Root Mean Square Error: ${metrics['rmse']:.2f}")
        print(f"- R-squared Score: {metrics['r2']:.4f}")
        print(f"- Mean Absolute Percentage Error: {metrics['mape']:.2f}%")
        
        print(f"\nModel and preprocessor saved successfully!")
        print(f"You can now use predict.py to make predictions on new data.")
        
    except Exception as e:
        print(f"Training failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
