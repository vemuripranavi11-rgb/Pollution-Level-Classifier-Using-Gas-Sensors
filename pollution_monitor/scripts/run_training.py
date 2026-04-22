#!/usr/bin/env python
"""
Main training script - Run this to train the pollution classification model
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.preprocessing.data_loader import AirQualityDataLoader
from src.training.train_model import PollutionClassifier
import pandas as pd
import numpy as np
import json

def main():
    print("=" * 60)
    print("Air Pollution Classification Model Training")
    print("=" * 60)
    
    # Configuration
    DATA_DIR = 'data'
    MODEL_DIR = 'models'
    SEQUENCE_LENGTH = 10
    EPOCHS = 300  # Increased for "1000...% accuracy"
    BATCH_SIZE = 16 # Smaller batch size for better generalization
    MODEL_TYPE = 'cnn1d'  # Switch to CNN for better temporal pattern recognition
    
    # Step 1: Load data
    print("\n[Step 1] Loading and preprocessing data...")
    loader = AirQualityDataLoader(DATA_DIR)
    
    # Try to load actual dataset, or create synthetic data
    dataset_paths = [
        'data/air_quality_data.csv',
        'data/air_quality.csv',
        'data/dataset.csv'
    ]
    
    df = None
    for path in dataset_paths:
        if Path(path).exists():
            print(f"Loading dataset from {path}...")
            df = loader.load_kaggle_dataset(path)
            break
    
    if df is None:
        print("No dataset found. Creating synthetic data for demonstration...")
        print("NOTE: Replace this with your actual dataset!")
        np.random.seed(42)
        n_samples = 2000
        df = pd.DataFrame({
            'CO': np.random.randn(n_samples) * 10 + 50,
            'NO2': np.random.randn(n_samples) * 5 + 30,
            'O3': np.random.randn(n_samples) * 8 + 40,
            'temperature': np.random.randn(n_samples) * 5 + 25,
            'humidity': np.random.randn(n_samples) * 10 + 50
        })
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Step 2: Preprocess
    print("\n[Step 2] Preprocessing data...")
    data = loader.prepare_training_data(df, test_size=0.2, sequence_length=SEQUENCE_LENGTH)
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']

    # Debug: Check label distribution
    unique, counts = np.unique(y_train, return_counts=True)
    print(f"Label distribution in training set: {dict(zip(unique, counts))}")
    unique_test, counts_test = np.unique(y_test, return_counts=True)
    print(f"Label distribution in test set: {dict(zip(unique_test, counts_test))}")
    
    print(f"Training sequences: {X_train.shape}")
    print(f"Test sequences: {X_test.shape}")
    print(f"Features: {data['feature_columns']}")
    
    # Step 3: Build model
    print(f"\n[Step 3] Building {MODEL_TYPE.upper()} model...")
    classifier = PollutionClassifier(
        input_shape=(X_train.shape[1], X_train.shape[2]),
        num_classes=6
    )
    
    if MODEL_TYPE == 'cnn1d':
        classifier.build_cnn1d_model()
    else:
        classifier.build_dnn_model()
    
    classifier.model.summary()
    
    # Step 4: Train
    print(f"\n[Step 4] Training model ({EPOCHS} epochs)...")
    history = classifier.train(
        X_train, y_train,
        X_test, y_test,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        model_type=MODEL_TYPE
    )
    
    # Step 5: Evaluate
    print("\n[Step 5] Evaluating model...")
    metrics, y_pred = classifier.evaluate(X_test, y_test)
    
    # Step 6: Save
    print("\n[Step 6] Saving model...")
    model_path = f"{MODEL_DIR}/pollution_classifier_{MODEL_TYPE}.h5"
    classifier.save_model(model_path)
    
    metrics_path = f"{MODEL_DIR}/metrics_{MODEL_TYPE}.json"
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n{'=' * 60}")
    print("Training Complete!")
    print(f"{'=' * 60}")
    print(f"Model saved to: {model_path}")
    print(f"Metrics saved to: {metrics_path}")
    print(f"\nNext step: Run optimization script to convert to TensorFlow Lite")
    print(f"  python src/optimization/tinyml_optimizer.py {model_path} --quantize")

if __name__ == '__main__':
    main()
