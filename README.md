# Hotel Sales Prediction using Deep Learning

A Python application that uses Artificial Neural Networks (ANN) to predict hotel sales for future days based on historical data.

## Features

- **Deep Learning Model**: Uses TensorFlow/Keras ANN for accurate predictions
- **Historical Data Analysis**: Processes past hotel sales data with seasonal patterns
- **Feature Engineering**: Extracts meaningful features from date, occupancy, and market data
- **Web Interface**: Easy-to-use Flask web application
- **Visualization**: Interactive charts showing predictions and model performance

## Installation

1. Clone this repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model
```bash
python train_model.py
```

### Making Predictions
```bash
python predict.py --date "2024-01-15"
```

### Running Web Interface
```bash
python app.py
```

## Project Structure

- `data/` - Sample hotel sales dataset
- `models/` - Trained model files
- `src/` - Source code modules
- `templates/` - HTML templates for web interface
- `static/` - CSS and JavaScript files
- `app.py` - Flask web application
- `train_model.py` - Model training script
- `predict.py` - Prediction script

## Model Features

The ANN model considers the following factors:
- Historical sales data
- Day of week patterns
- Seasonal trends
- Holiday effects
- Room occupancy rates
- Average daily rate (ADR)
- Market segment data

## Performance

The model achieves high accuracy in predicting hotel sales with proper feature engineering and sufficient historical data.
