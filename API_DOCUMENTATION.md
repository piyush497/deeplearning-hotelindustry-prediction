# Hotel Sales Prediction API Documentation

## Overview

The Hotel Sales Prediction API provides endpoints for training models and making revenue predictions using artificial neural networks.

## Base URL

```
http://localhost:5000
```

## Authentication

Currently, no authentication is required for API access.

## Endpoints

### 1. Single Date Prediction

**POST** `/api/predict`

Predict hotel revenue for a specific date.

#### Request Body
```json
{
    "date": "2024-01-15"
}
```

#### Response
```json
{
    "success": true,
    "prediction": {
        "date": "2024-01-15",
        "predicted_revenue": 42350.75,
        "day_of_week": 0,
        "is_weekend": false,
        "month": 1
    }
}
```

### 2. Date Range Prediction

**POST** `/api/predict`

Predict hotel revenue for a range of dates.

#### Request Body
```json
{
    "start_date": "2024-01-15",
    "end_date": "2024-01-21"
}
```

#### Response
```json
{
    "success": true,
    "predictions": [
        {
            "date": "2024-01-15",
            "predicted_revenue": 42350.75,
            "day_of_week": 0,
            "is_weekend": false,
            "month": 1
        },
        ...
    ],
    "total_revenue": 295456.25,
    "average_daily_revenue": 42208.04
}
```

### 3. Model Training

**POST** `/api/train`

Train a new model with custom configuration.

#### Request Body
```json
{
    "epochs": 150,
    "batch_size": 64,
    "hidden_layers": [256, 128, 64, 32],
    "dropout_rate": 0.2,
    "learning_rate": 0.001,
    "patience": 20
}
```

#### Response
```json
{
    "success": true,
    "metrics": {
        "mae": 1250.45,
        "rmse": 1850.32,
        "r2": 0.8756,
        "mape": 3.45
    }
}
```

## Error Responses

### 400 Bad Request
```json
{
    "error": "Invalid request data"
}
```

### 500 Internal Server Error
```json
{
    "error": "Model not available"
}
```

## Usage Examples

### Python
```python
import requests
import json

# Single date prediction
url = "http://localhost:5000/api/predict"
data = {"date": "2024-01-15"}
response = requests.post(url, json=data)
result = response.json()
print(f"Predicted revenue: ${result['prediction']['predicted_revenue']:,.2f}")

# Date range prediction
data = {
    "start_date": "2024-01-15",
    "end_date": "2024-01-21"
}
response = requests.post(url, json=data)
result = response.json()
print(f"Total revenue: ${result['total_revenue']:,.2f}")
```

### JavaScript
```javascript
// Single date prediction
fetch('/api/predict', {
    method: 'POST',
    headers: {
        'Content-Type': 'application/json',
    },
    body: JSON.stringify({
        date: '2024-01-15'
    })
})
.then(response => response.json())
.then(data => {
    console.log('Predicted revenue:', data.prediction.predicted_revenue);
});
```

### cURL
```bash
# Single date prediction
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"date": "2024-01-15"}'

# Date range prediction
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"start_date": "2024-01-15", "end_date": "2024-01-21"}'
```

## Rate Limiting

- 100 requests per hour per IP address
- Maximum 100 dates per batch prediction request

## Data Format

### Date Format
All dates should be in ISO format: `YYYY-MM-DD`

### Revenue Format
Revenue values are returned as floating-point numbers in USD.

### Day of Week
- 0 = Monday
- 1 = Tuesday
- 2 = Wednesday
- 3 = Thursday
- 4 = Friday
- 5 = Saturday
- 6 = Sunday

## Model Information

- **Algorithm**: Artificial Neural Network (ANN)
- **Framework**: TensorFlow/Keras
- **Features**: 50+ engineered features including seasonal patterns, holidays, and historical trends
- **Training Data**: 4 years of historical hotel data (2020-2023)
- **Update Frequency**: Model can be retrained as needed

## Support

For technical support or questions about the API, please refer to the project documentation or create an issue in the repository.
