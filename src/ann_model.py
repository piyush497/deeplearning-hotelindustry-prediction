import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

class HotelSalesANN:
    """Artificial Neural Network for hotel sales prediction."""
    
    def __init__(self, input_dim=None, hidden_layers=[128, 64, 32], dropout_rate=0.3, 
                 learning_rate=0.001, activation='relu'):
        """
        Initialize the ANN model.
        
        Parameters:
        - input_dim: Number of input features
        - hidden_layers: List of hidden layer sizes
        - dropout_rate: Dropout rate for regularization
        - learning_rate: Learning rate for optimizer
        - activation: Activation function for hidden layers
        """
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.activation = activation
        self.model = None
        self.history = None
        
    def build_model(self):
        """
        Build the neural network architecture.
        """
        if self.input_dim is None:
            raise ValueError("input_dim must be specified before building model")
        
        # Clear any existing models
        tf.keras.backend.clear_session()
        
        # Input layer
        inputs = layers.Input(shape=(self.input_dim,), name='input_layer')
        
        # Hidden layers
        x = inputs
        for i, units in enumerate(self.hidden_layers):
            x = layers.Dense(
                units, 
                activation=self.activation,
                kernel_initializer='he_normal',
                name=f'hidden_{i+1}'
            )(x)
            
            # Batch normalization
            x = layers.BatchNormalization(name=f'batch_norm_{i+1}')(x)
            
            # Dropout for regularization
            x = layers.Dropout(self.dropout_rate, name=f'dropout_{i+1}')(x)
        
        # Output layer (regression)
        outputs = layers.Dense(1, activation='linear', name='output_layer')(x)
        
        # Create model
        self.model = keras.Model(inputs=inputs, outputs=outputs, name='hotel_sales_ann')
        
        # Compile model
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        return self.model
    
    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=100, 
              batch_size=32, verbose=1, early_stopping=True, patience=15):
        """
        Train the neural network.
        
        Parameters:
        - X_train: Training features
        - y_train: Training targets
        - X_val: Validation features
        - y_val: Validation targets
        - epochs: Number of training epochs
        - batch_size: Batch size for training
        - verbose: Verbosity level
        - early_stopping: Whether to use early stopping
        - patience: Patience for early stopping
        
        Returns:
        - Training history
        """
        if self.model is None:
            self.input_dim = X_train.shape[1]
            self.build_model()
        
        # Callbacks
        callbacks = []
        
        if early_stopping and X_val is not None:
            early_stop = keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            )
            callbacks.append(early_stop)
        
        # Learning rate reduction
        lr_reduce = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss' if X_val is not None else 'loss',
            factor=0.5,
            patience=10,
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(lr_reduce)
        
        # Prepare validation data
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        # Train the model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        return self.history
    
    def predict(self, X):
        """
        Make predictions using the trained model.
        
        Parameters:
        - X: Input features
        
        Returns:
        - Predictions
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        return self.model.predict(X)
    
    def evaluate(self, X_test, y_test, y_scaler=None):
        """
        Evaluate the model performance.
        
        Parameters:
        - X_test: Test features
        - y_test: True test targets
        - y_scaler: Scaler to inverse transform predictions
        
        Returns:
        - Dictionary with evaluation metrics
        """
        # Make predictions
        y_pred_scaled = self.predict(X_test).flatten()
        
        # Inverse transform if scaler provided
        if y_scaler is not None:
            y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
            y_true = y_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
        else:
            y_pred = y_pred_scaled
            y_true = y_test
        
        # Calculate metrics
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        
        # Mean Absolute Percentage Error
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-6))) * 100
        
        metrics = {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2,
            'mape': mape,
            'predictions': y_pred,
            'true_values': y_true
        }
        
        return metrics
    
    def plot_training_history(self, save_path=None):
        """
        Plot training history.
        
        Parameters:
        - save_path: Path to save the plot
        """
        if self.history is None:
            print("No training history available.")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss plot
        axes[0].plot(self.history.history['loss'], label='Training Loss')
        if 'val_loss' in self.history.history:
            axes[0].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # MAE plot
        axes[1].plot(self.history.history['mae'], label='Training MAE')
        if 'val_mae' in self.history.history:
            axes[1].plot(self.history.history['val_mae'], label='Validation MAE')
        axes[1].set_title('Model MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_predictions(self, y_true, y_pred, save_path=None):
        """
        Plot predictions vs actual values.
        
        Parameters:
        - y_true: True values
        - y_pred: Predicted values
        - save_path: Path to save the plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Scatter plot
        axes[0].scatter(y_true, y_pred, alpha=0.6)
        axes[0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        axes[0].set_xlabel('Actual Revenue')
        axes[0].set_ylabel('Predicted Revenue')
        axes[0].set_title('Predictions vs Actual')
        axes[0].grid(True)
        
        # Residuals plot
        residuals = y_true - y_pred
        axes[1].scatter(y_pred, residuals, alpha=0.6)
        axes[1].axhline(y=0, color='r', linestyle='--')
        axes[1].set_xlabel('Predicted Revenue')
        axes[1].set_ylabel('Residuals')
        axes[1].set_title('Residual Plot')
        axes[1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def save_model(self, model_path, weights_path=None):
        """
        Save the trained model.
        
        Parameters:
        - model_path: Path to save the model
        - weights_path: Path to save weights separately (optional)
        """
        if self.model is None:
            raise ValueError("No model to save. Train the model first.")
        
        # Save the entire model
        self.model.save(model_path)
        
        # Optionally save weights separately
        if weights_path:
            self.model.save_weights(weights_path)
        
        # Save model configuration
        config = {
            'input_dim': self.input_dim,
            'hidden_layers': self.hidden_layers,
            'dropout_rate': self.dropout_rate,
            'learning_rate': self.learning_rate,
            'activation': self.activation
        }
        
        config_path = model_path.replace('.h5', '_config.joblib')
        joblib.dump(config, config_path)
    
    def load_model(self, model_path):
        """
        Load a saved model.
        
        Parameters:
        - model_path: Path to the saved model
        """
        # Load the model
        self.model = keras.models.load_model(model_path)
        
        # Load configuration if available
        config_path = model_path.replace('.h5', '_config.joblib')
        if os.path.exists(config_path):
            config = joblib.load(config_path)
            self.input_dim = config['input_dim']
            self.hidden_layers = config['hidden_layers']
            self.dropout_rate = config['dropout_rate']
            self.learning_rate = config['learning_rate']
            self.activation = config['activation']
    
    def get_model_summary(self):
        """
        Get model summary.
        """
        if self.model is None:
            return "Model not built yet."
        
        return self.model.summary()
    
    def feature_importance_analysis(self, X_test, y_test, feature_names=None):
        """
        Analyze feature importance using permutation importance.
        
        Parameters:
        - X_test: Test features
        - y_test: Test targets
        - feature_names: Names of features
        
        Returns:
        - Feature importance scores
        """
        if self.model is None:
            raise ValueError("Model not trained yet.")
        
        # Baseline performance
        baseline_score = self.model.evaluate(X_test, y_test, verbose=0)[0]  # MSE
        
        importances = []
        
        for i in range(X_test.shape[1]):
            # Create a copy and shuffle one feature
            X_permuted = X_test.copy()
            np.random.shuffle(X_permuted[:, i])
            
            # Calculate performance with shuffled feature
            permuted_score = self.model.evaluate(X_permuted, y_test, verbose=0)[0]
            
            # Importance is the increase in error
            importance = permuted_score - baseline_score
            importances.append(importance)
        
        # Create feature importance dataframe
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(len(importances))]
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        return importance_df
