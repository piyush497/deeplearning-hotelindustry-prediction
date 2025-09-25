import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_hotel_sales_data(start_date='2020-01-01', end_date='2023-12-31', hotel_capacity=200):
    """Generate realistic hotel sales data with seasonal patterns, trends, and noise."""
    
    # Create date range
    date_range = pd.date_range(start=start_date, end=end_date, freq='D')
    
    data = []
    
    for date in date_range:
        # Extract date features
        day_of_week = date.weekday()  # 0=Monday, 6=Sunday
        month = date.month
        day_of_year = date.timetuple().tm_yday
        is_weekend = 1 if day_of_week >= 5 else 0
        
        # Seasonal patterns
        seasonal_factor = 1 + 0.3 * np.sin(2 * np.pi * day_of_year / 365.25)  # Annual seasonality
        monthly_factor = 1 + 0.2 * np.sin(2 * np.pi * month / 12)  # Monthly patterns
        
        # Weekend boost
        weekend_factor = 1.4 if is_weekend else 1.0
        
        # Holiday effects (simplified - major holidays)
        holiday_factor = 1.0
        if (month == 12 and 20 <= date.day <= 31) or (month == 1 and date.day <= 5):  # Christmas/New Year
            holiday_factor = 1.8
        elif month == 7 or month == 8:  # Summer vacation
            holiday_factor = 1.5
        elif month == 11 and 20 <= date.day <= 30:  # Thanksgiving period
            holiday_factor = 1.3
        
        # Base occupancy rate (0.4 to 0.95)
        base_occupancy = 0.6 + 0.2 * seasonal_factor * monthly_factor * weekend_factor * holiday_factor
        
        # Add some random noise
        noise = np.random.normal(0, 0.1)
        occupancy_rate = np.clip(base_occupancy + noise, 0.1, 0.98)
        
        # Calculate rooms sold
        rooms_sold = int(occupancy_rate * hotel_capacity)
        
        # Average Daily Rate (ADR) - varies with demand
        base_adr = 120  # Base rate
        demand_multiplier = 0.5 + 1.5 * occupancy_rate  # Higher occupancy = higher rates
        seasonal_adr_factor = 1 + 0.4 * np.sin(2 * np.pi * day_of_year / 365.25)
        
        adr = base_adr * demand_multiplier * seasonal_adr_factor * (1 + np.random.normal(0, 0.1))
        adr = max(80, min(300, adr))  # Clamp between $80-$300
        
        # Revenue calculation
        revenue = rooms_sold * adr
        
        # Market segments (simplified)
        business_pct = 0.4 + 0.2 * (1 - is_weekend) + np.random.normal(0, 0.1)
        leisure_pct = 0.6 - business_pct + np.random.normal(0, 0.05)
        business_pct = max(0.1, min(0.8, business_pct))
        leisure_pct = max(0.2, min(0.9, 1 - business_pct))
        
        # Weather impact (simplified - temperature effect)
        temp_factor = 1 + 0.1 * np.sin(2 * np.pi * day_of_year / 365.25)  # Seasonal temperature
        weather_score = 70 + 20 * temp_factor + np.random.normal(0, 10)  # Temperature in F
        
        # Competitor pricing (inverse relationship)
        competitor_adr = adr * (0.9 + 0.2 * np.random.random())
        
        data.append({
            'date': date,
            'day_of_week': day_of_week,
            'month': month,
            'day_of_year': day_of_year,
            'is_weekend': is_weekend,
            'occupancy_rate': round(occupancy_rate, 3),
            'rooms_sold': rooms_sold,
            'adr': round(adr, 2),
            'revenue': round(revenue, 2),
            'business_segment_pct': round(business_pct, 3),
            'leisure_segment_pct': round(leisure_pct, 3),
            'weather_score': round(weather_score, 1),
            'competitor_adr': round(competitor_adr, 2),
            'seasonal_factor': round(seasonal_factor, 3),
            'holiday_factor': round(holiday_factor, 2)
        })
    
    df = pd.DataFrame(data)
    
    # Add some derived features
    df['revenue_per_available_room'] = df['revenue'] / hotel_capacity
    df['days_since_start'] = (df['date'] - df['date'].min()).dt.days
    
    # Add lagged features (previous day values)
    df['prev_day_occupancy'] = df['occupancy_rate'].shift(1)
    df['prev_day_adr'] = df['adr'].shift(1)
    df['prev_day_revenue'] = df['revenue'].shift(1)
    
    # Add rolling averages (7-day)
    df['avg_7day_occupancy'] = df['occupancy_rate'].rolling(window=7, min_periods=1).mean()
    df['avg_7day_adr'] = df['adr'].rolling(window=7, min_periods=1).mean()
    df['avg_7day_revenue'] = df['revenue'].rolling(window=7, min_periods=1).mean()
    
    return df

if __name__ == "__main__":
    # Generate the dataset
    print("Generating hotel sales dataset...")
    df = generate_hotel_sales_data()
    
    # Save to CSV
    df.to_csv('hotel_sales_data.csv', index=False)
    print(f"Dataset generated with {len(df)} records")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Average occupancy: {df['occupancy_rate'].mean():.2%}")
    print(f"Average ADR: ${df['adr'].mean():.2f}")
    print(f"Average daily revenue: ${df['revenue'].mean():.2f}")
    
    # Display sample data
    print("\nSample data:")
    print(df.head(10))
    
    print("\nDataset info:")
    print(df.info())
