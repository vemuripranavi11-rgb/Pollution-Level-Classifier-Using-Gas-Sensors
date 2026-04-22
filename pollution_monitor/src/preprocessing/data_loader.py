"""
Data loading and preprocessing for air quality datasets
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from src.utils.label_encoder import PollutionLabelEncoder

class AirQualityDataLoader:
    """Load and preprocess air quality datasets"""
    
    def __init__(self, data_dir='data'):
        self.data_dir = Path(data_dir)
        self.scaler = StandardScaler()
        self.label_encoder = PollutionLabelEncoder()
        
    def load_kaggle_dataset(self, file_path):
        """Load dataset from Kaggle CSV file"""
        df = pd.read_csv(file_path)
        return df
    
    def calculate_aqi(self, row):
        """
        Calculate Air Quality Index from sensor readings
        Simplified AQI calculation based on CO, NO2, O3 concentrations
        """
        # Normalize sensor values to approximate AQI (0-300 range)
        # This is a simplified calculation - adjust based on your sensor calibration
        co = row.get('CO', 0) if 'CO' in row else 0
        no2 = row.get('NO2', 0) if 'NO2' in row else 0
        o3 = row.get('O3', 0) if 'O3' in row else 0
        pm25 = row.get('PM2.5', 0) if 'PM2.5' in row else 0
        
        # Weighted average (adjust weights based on your sensors)
        aqi = (co * 0.3 + no2 * 0.3 + o3 * 0.2 + pm25 * 0.2)
        
        # Scale to 0-300 range (adjust based on your sensor ranges)
        aqi = np.clip(aqi, 0, 300)
        
        return aqi
    
    def preprocess_data(self, df):
        """
        Preprocess dataset: handle missing values, normalize, create labels
        """
        # Select relevant columns (adjust based on your dataset)
        feature_columns = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene']
        
        # Filter only existing columns
        feature_columns = [col for col in feature_columns if col in df.columns]
        
        # Extract features
        X = df[feature_columns].copy()
        
        # Handle missing values - Interpolate for time series, then ffill/bfill
        X = X.interpolate(method='linear', limit_direction='both').fillna(0)
        
        # Calculate AQI and create labels
        labels = []
        aqi_values = []
        
        # Use existing AQI_Bucket if available
        if 'AQI_Bucket' in df.columns:
            # Drop rows with missing target
            valid_indices = df['AQI_Bucket'].notna()
            X = X[valid_indices].copy()
            aqi_buckets = df.loc[valid_indices, 'AQI_Bucket'].values
            aqi_col = df.loc[valid_indices, 'AQI'].fillna(0).values
            
            for bucket in aqi_buckets:
                labels.append(self.label_encoder.encode(bucket))
            aqi_values = aqi_col
        else:
            # Fallback to calculation
            for idx, row in X.iterrows():
                aqi = self.calculate_aqi(row)
                aqi_values.append(aqi)
                label = self.label_encoder.classify_from_aqi(aqi)
                labels.append(self.label_encoder.encode(label))
        
        # Add AQI to dataframe
        X['AQI'] = aqi_values
        X['label'] = labels
        
        return X, feature_columns
    
    def normalize_features(self, X_train, X_test=None, feature_columns=None):
        """Normalize features using StandardScaler"""
        if feature_columns is None:
            feature_columns = [col for col in X_train.columns if col not in ['AQI', 'label']]
        
        X_train_scaled = X_train.copy()
        X_train_scaled[feature_columns] = self.scaler.fit_transform(X_train[feature_columns])
        
        if X_test is not None:
            X_test_scaled = X_test.copy()
            X_test_scaled[feature_columns] = self.scaler.transform(X_test[feature_columns])
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
    
    def create_sequences(self, X, y, sequence_length=10):
        """
        Create sequences for time-series classification
        Uses sliding window approach
        """
        sequences = []
        labels = []
        
        # Handle 2D input (samples, features)
        if len(X.shape) == 2:
            for i in range(len(X) - sequence_length + 1):
                seq = X[i:i+sequence_length]
                label = y[i+sequence_length-1]  # Use last label in sequence
                sequences.append(seq)
                labels.append(label)
        else:
            # Already in sequence format
            sequences = X
            labels = y
        
        return np.array(sequences), np.array(labels)
    
    def prepare_training_data(self, df, test_size=0.2, sequence_length=10):
        """
        Complete data preparation pipeline
        """
        # Preprocess
        X, feature_columns = self.preprocess_data(df)
        
        # Split features and labels
        y = X['label'].values
        X_features = X[feature_columns].values
        
        # Normalize
        X_normalized = self.scaler.fit_transform(X_features)
        
        # Create sequences
        X_seq, y_seq = self.create_sequences(X_normalized, y, sequence_length)
        
        # Train-test split
        split_idx = int(len(X_seq) * (1 - test_size))
        X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
        y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'feature_columns': feature_columns,
            'scaler': self.scaler
        }
