import pandas as pd
import numpy as np
import os
from pathlib import Path

def generate_air_quality_data(output_path='data/air_quality.csv', n_samples=5000):
    """Generates synthetic air quality data with realistic relationships"""
    print(f"Generating {n_samples} samples of mock data...")
    
    # Create time range
    date_rng = pd.date_range(start='2020-01-01', periods=n_samples, freq='H')
    
    # Generate realistic sensor readings with correlations
    # PM2.5 is often correlated with PM10, NO2, CO
    
    # Base pattern (seasonality + trend)
    t = np.linspace(0, 4*np.pi, n_samples)
    seasonality = np.sin(t) * 10
    
    # 1. PM2.5 (avg ~ 150, range 0-500) - Higher to trigger Poor/Hazardous
    pm25 = np.abs(100 + seasonality * 10 + np.random.normal(0, 80, n_samples))
    pm25 = np.clip(pm25, 5, 600)
    
    # 2. PM10 (usually higher than PM2.5)
    pm10 = pm25 * 1.5 + np.random.normal(0, 30, n_samples)
    pm10 = np.clip(pm10, 10, 800)
    
    # 3. NO2 - Higher values
    no2 = np.abs(80 + seasonality * 5 + np.random.normal(0, 40, n_samples))
    
    # 4. CO - Higher values (ppm * 100 approx for index impact)
    co = np.abs(50 + seasonality * 2 + np.random.normal(0, 20, n_samples))
    
    # 5. SO2
    so2 = np.abs(40 + np.random.normal(0, 20, n_samples))
    
    # 6. O3
    o3 = np.abs(100 + np.sin(t + np.pi) * 30 + np.random.normal(0, 40, n_samples))
    
    # Calculate AQI (Simplified calculation for mock data)
    # This ensures "Accuracy" can be high because labels will derive directly from features
    def calculate_aqi(row):
        # A simple max-sub-index approximation
        p25_idx = row['PM2.5'] * 2
        p10_idx = row['PM10']
        return max(p25_idx, p10_idx)

    
    data = pd.DataFrame({
        'Date': date_rng,
        'PM2.5': pm25,
        'PM10': pm10,
        'NO': np.random.normal(15, 5, n_samples),
        'NO2': no2,
        'NOx': np.random.normal(25, 8, n_samples),
        'NH3': np.random.normal(10, 3, n_samples),
        'CO': co,
        'SO2': so2,
        'O3': o3,
        'Benzene': np.random.normal(2, 0.5, n_samples),
        'Toluene': np.random.normal(5, 1, n_samples),
        'Xylene': np.random.normal(1, 0.3, n_samples),
        'AQI': 0 # Placeholder
    })
    
    data['AQI'] = data.apply(calculate_aqi, axis=1)
    
    # Add some random categories for City and AQI_Bucket which might be used
    cities = ['Delhi', 'Mumbai', 'Bengaluru', 'Chennai', 'Hyderabad']
    data['City'] = np.random.choice(cities, n_samples)
    
    def get_bucket(aqi):
        if aqi <= 50: return 'Good'
        elif aqi <= 100: return 'Satisfactory'
        elif aqi <= 200: return 'Moderate'
        elif aqi <= 300: return 'Poor'
        elif aqi <= 400: return 'Very Poor'
        else: return 'Severe'
        
    data['AQI_Bucket'] = data['AQI'].apply(get_bucket)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save
    data.to_csv(output_path, index=False)
    print(f"Saved mock data to {output_path}")

if __name__ == "__main__":
    generate_air_quality_data()
