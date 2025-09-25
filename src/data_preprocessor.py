import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib
from datetime import datetime, timedelta

class HotelDataPreprocessor:
    """Data preprocessing and feature engineering for hotel sales prediction."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.target_scaler = MinMaxScaler()
        self.feature_columns = None
        self.target_column = 'revenue'
        
    def create_features(self, df):
        """
        Create additional features from the raw data.
        
        Parameters:
        - df: DataFrame with hotel data
        
        Returns:
        - DataFrame with engineered features
        """
        df = df.copy()
        
        # Ensure date column is datetime
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            
            # Extract date features
            df['year'] = df['date'].dt.year
            df['month'] = df['date'].dt.month
            df['day'] = df['date'].dt.day
            df['day_of_week'] = df['date'].dt.dayofweek
            df['day_of_year'] = df['date'].dt.dayofyear
            df['week_of_year'] = df['date'].dt.isocalendar().week
            df['quarter'] = df['date'].dt.quarter
            
            # Cyclical encoding for temporal features
            df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
            df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
            df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
            df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
            df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
            df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)
        
        # Weekend indicator
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Season indicators
        df['is_spring'] = df['month'].isin([3, 4, 5]).astype(int)
        df['is_summer'] = df['month'].isin([6, 7, 8]).astype(int)
        df['is_fall'] = df['month'].isin([9, 10, 11]).astype(int)
        df['is_winter'] = df['month'].isin([12, 1, 2]).astype(int)
        
        # Holiday indicators (simplified)
        df['is_holiday_season'] = ((df['month'] == 12) & (df['day'] >= 20) | 
                                  (df['month'] == 1) & (df['day'] <= 5)).astype(int)
        df['is_summer_vacation'] = df['month'].isin([7, 8]).astype(int)
        
        # Revenue per room metrics
        if 'revenue' in df.columns and 'rooms_sold' in df.columns:
            df['revenue_per_room'] = df['revenue'] / (df['rooms_sold'] + 1e-6)
        
        # Demand indicators
        if 'occupancy_rate' in df.columns:
            df['high_demand'] = (df['occupancy_rate'] > 0.8).astype(int)
            df['low_demand'] = (df['occupancy_rate'] < 0.4).astype(int)
            df['occupancy_squared'] = df['occupancy_rate'] ** 2
        
        # Price positioning
        if 'adr' in df.columns and 'competitor_adr' in df.columns:
            df['price_premium'] = df['adr'] - df['competitor_adr']
            df['price_ratio'] = df['adr'] / (df['competitor_adr'] + 1e-6)
        
        return df
    
    def create_lagged_features(self, df, lag_days=[1, 3, 7, 14, 30]):
        """
        Create lagged features for time series prediction.
        
        Parameters:
        - df: DataFrame sorted by date
        - lag_days: List of lag periods to create
        
        Returns:
        - DataFrame with lagged features
        """
        df = df.copy()
        df = df.sort_values('date')
        
        # Key columns to create lags for
        lag_columns = ['revenue', 'occupancy_rate', 'adr', 'rooms_sold']
        
        for col in lag_columns:
            if col in df.columns:
                for lag in lag_days:
                    df[f'{col}_lag_{lag}'] = df[col].shift(lag)
        
        # Rolling statistics
        for col in lag_columns:
            if col in df.columns:
                df[f'{col}_rolling_7_mean'] = df[col].rolling(window=7, min_periods=1).mean()
                df[f'{col}_rolling_7_std'] = df[col].rolling(window=7, min_periods=1).std()
                df[f'{col}_rolling_30_mean'] = df[col].rolling(window=30, min_periods=1).mean()
                df[f'{col}_rolling_30_std'] = df[col].rolling(window=30, min_periods=1).std()
        
        # Create specific features expected by the model
        if 'occupancy_rate' in df.columns:
            df['prev_day_occupancy'] = df['occupancy_rate'].shift(1)
            df['avg_7day_occupancy'] = df['occupancy_rate'].rolling(window=7, min_periods=1).mean()
        
        if 'adr' in df.columns:
            df['prev_day_adr'] = df['adr'].shift(1)
            df['avg_7day_adr'] = df['adr'].rolling(window=7, min_periods=1).mean()
            
        if 'revenue' in df.columns:
            df['prev_day_revenue'] = df['revenue'].shift(1)
            df['avg_7day_revenue'] = df['revenue'].rolling(window=7, min_periods=1).mean()
        
        return df
    
    def prepare_sequences(self, df, sequence_length=30, target_col='revenue'):
        """
        Prepare sequences for LSTM/RNN models.
        
        Parameters:
        - df: DataFrame with features
        - sequence_length: Number of days to look back
        - target_col: Target column name
        
        Returns:
        - X: Feature sequences
        - y: Target values
        """
        # Select feature columns (exclude date and target)
        feature_cols = [col for col in df.columns if col not in ['date', target_col]]
        
        # Fill NaN values
        df_clean = df[feature_cols + [target_col]].ffill().fillna(0)
        
        X, y = [], []
        
        for i in range(sequence_length, len(df_clean)):
            # Get sequence of features
            X.append(df_clean[feature_cols].iloc[i-sequence_length:i].values)
            # Get target value
            y.append(df_clean[target_col].iloc[i])
        
        return np.array(X), np.array(y)
    
    def fit_transform(self, df, target_col='revenue', test_size=0.2, sequence_length=None):
        """
        Fit the preprocessor and transform the data.
        
        Parameters:
        - df: Raw DataFrame
        - target_col: Target column name
        - test_size: Proportion of data for testing
        - sequence_length: If provided, create sequences for RNN models
        
        Returns:
        - Dictionary with train/test splits and scalers
        """
        # Create features
        df_processed = self.create_features(df)
        df_processed = self.create_lagged_features(df_processed)
        
        # Remove rows with NaN values (from lagging)
        df_processed = df_processed.dropna()
        
        if sequence_length:
            # Prepare sequences for RNN models
            X, y = self.prepare_sequences(df_processed, sequence_length, target_col)
            
            # Split data
            split_idx = int(len(X) * (1 - test_size))
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            
            # Scale features (reshape for scaling)
            n_samples, n_timesteps, n_features = X_train.shape
            X_train_reshaped = X_train.reshape(-1, n_features)
            X_test_reshaped = X_test.reshape(-1, n_features)
            
            # Fit and transform features
            X_train_scaled = self.scaler.fit_transform(X_train_reshaped)
            X_test_scaled = self.scaler.transform(X_test_reshaped)
            
            # Reshape back
            X_train_scaled = X_train_scaled.reshape(n_samples, n_timesteps, n_features)
            X_test_scaled = X_test_scaled.reshape(X_test.shape[0], n_timesteps, n_features)
            
        else:
            # Standard tabular approach
            # Select feature columns
            feature_cols = [col for col in df_processed.columns 
                          if col not in ['date', target_col]]
            
            X = df_processed[feature_cols].fillna(0)
            y = df_processed[target_col]
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, shuffle=False
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            self.feature_columns = feature_cols
        
        # Scale target
        y_train_scaled = self.target_scaler.fit_transform(y_train.values.reshape(-1, 1)).flatten()
        y_test_scaled = self.target_scaler.transform(y_test.values.reshape(-1, 1)).flatten()
        
        return {
            'X_train': X_train_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train_scaled,
            'y_test': y_test_scaled,
            'y_train_original': y_train,
            'y_test_original': y_test,
            'feature_columns': self.feature_columns
        }
    
    def transform_new_data(self, df):
        """
        Transform new data using fitted scalers.
        
        Parameters:
        - df: New DataFrame to transform
        
        Returns:
        - Scaled features
        """
        # Create features
        df_processed = self.create_features(df)
        df_processed = self.create_lagged_features(df_processed)
        
        # Select same features as training
        if self.feature_columns:
            X = df_processed[self.feature_columns].fillna(0)
            return self.scaler.transform(X)
        else:
            raise ValueError("Preprocessor not fitted yet. Call fit_transform first.")
    
    def inverse_transform_target(self, y_scaled):
        """
        Convert scaled target values back to original scale.
        
        Parameters:
        - y_scaled: Scaled target values
        
        Returns:
        - Original scale target values
        """
        return self.target_scaler.inverse_transform(y_scaled.reshape(-1, 1)).flatten()
    
    def save_preprocessor(self, filepath):
        """Save the fitted preprocessor."""
        joblib.dump({
            'scaler': self.scaler,
            'target_scaler': self.target_scaler,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column
        }, filepath)
    
    def load_preprocessor(self, filepath):
        """Load a fitted preprocessor."""
        data = joblib.load(filepath)
        self.scaler = data['scaler']
        self.target_scaler = data['target_scaler']
        self.feature_columns = data['feature_columns']
        self.target_column = data['target_column']
