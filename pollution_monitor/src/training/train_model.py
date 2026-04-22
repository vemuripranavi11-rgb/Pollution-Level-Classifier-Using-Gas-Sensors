"""
Model training script for pollution level classification
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import json
from pathlib import Path

class PollutionClassifier:
    """Lightweight deep learning model for pollution classification"""
    
    def __init__(self, input_shape, num_classes=4):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        
    def build_dnn_model(self):
        """Build a lightweight DNN model"""
        model = keras.Sequential([
            layers.Input(shape=self.input_shape),
            layers.Flatten(),
            layers.Dense(32, activation='relu', name='dense_1'),
            layers.Dropout(0.2),
            layers.Dense(16, activation='relu', name='dense_2'),
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation='softmax', name='output')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def build_cnn1d_model(self):
        """Build a 1D CNN model for sequence classification"""
        model = keras.Sequential([
            layers.Input(shape=self.input_shape),
            layers.Conv1D(filters=16, kernel_size=3, activation='relu', name='conv1d_1'),
            layers.MaxPooling1D(pool_size=2, name='maxpool_1'),
            layers.Conv1D(filters=8, kernel_size=3, activation='relu', name='conv1d_2'),
            layers.GlobalAveragePooling1D(name='global_avg_pool'),
            layers.Dense(16, activation='relu', name='dense_1'),
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation='softmax', name='output')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def build_cnn1d_tflite_micro_compatible(self):
        """
        Build a 1D CNN model compatible with TFLite Micro (ESP32)
        Uses Reshape + Conv2D instead of Conv1D to avoid EXPAND_DIMS operation
        """
        # Input shape: (sequence_length, features) e.g., (10, 12)
        # Reshape to (sequence_length, features, 1) for Conv2D compatibility
        model = keras.Sequential([
            layers.Input(shape=self.input_shape),
            # Reshape to add channel dimension: (batch, seq_len, features) -> (batch, seq_len, features, 1)
            layers.Reshape((self.input_shape[0], self.input_shape[1], 1)),
            # Use Conv2D with kernel_size (3, 1) to simulate Conv1D
            layers.Conv2D(filters=16, kernel_size=(3, 1), activation='relu', name='conv2d_1'),
            layers.MaxPooling2D(pool_size=(2, 1), name='maxpool_1'),
            layers.Conv2D(filters=8, kernel_size=(3, 1), activation='relu', name='conv2d_2'),
            # Global average pooling
            layers.GlobalAveragePooling2D(name='global_avg_pool'),
            layers.Dense(16, activation='relu', name='dense_1'),
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation='softmax', name='output')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32, 
              model_type='dnn', callbacks=None):
        """Train the model"""
        if self.model is None:
            if model_type == 'cnn1d':
                self.build_cnn1d_model()
            else:
                self.build_dnn_model()
        
        # Default callbacks
        if callbacks is None:
            callbacks = [
                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-6
                )
            ]
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred_proba = self.model.predict(X_test)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        metrics = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1)
        }
        
        print("\n" + "="*50)
        print("Model Evaluation Metrics")
        print("="*50)
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, 
              target_names=['Good', 'Satisfactory', 'Moderate', 'Poor', 'Very Poor', 'Severe']))
        
        return metrics, y_pred
    
    def save_model(self, filepath):
        """Save model to file"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load model from file"""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")

def main():
    """Main training function"""
    import sys
    sys.path.append('.')
    from src.preprocessing.data_loader import AirQualityDataLoader
    
    # Configuration
    DATA_DIR = 'data'
    MODEL_DIR = 'models'
    SEQUENCE_LENGTH = 10
    EPOCHS = 100
    BATCH_SIZE = 32
    MODEL_TYPE = 'dnn'  # or 'cnn1d'
    
    print("Loading and preprocessing data...")
    loader = AirQualityDataLoader(DATA_DIR)
    
    # Load dataset (replace with your actual dataset path)
    # Example: df = loader.load_kaggle_dataset('data/air_quality_data.csv')
    # For now, create synthetic data for demonstration
    print("Creating synthetic dataset for demonstration...")
    np.random.seed(42)
    n_samples = 1000
    df = pd.DataFrame({
        'CO': np.random.randn(n_samples) * 10 + 50,
        'NO2': np.random.randn(n_samples) * 5 + 30,
        'O3': np.random.randn(n_samples) * 8 + 40,
        'temperature': np.random.randn(n_samples) * 5 + 25,
        'humidity': np.random.randn(n_samples) * 10 + 50
    })
    
    # Prepare data
    data = loader.prepare_training_data(df, test_size=0.2, sequence_length=SEQUENCE_LENGTH)
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    
    # Build and train model
    print("\nBuilding model...")
    classifier = PollutionClassifier(
        input_shape=(X_train.shape[1], X_train.shape[2]),
        num_classes=4
    )
    
    if MODEL_TYPE == 'cnn1d':
        # Use TFLite Micro compatible version to avoid EXPAND_DIMS
        classifier.build_cnn1d_tflite_micro_compatible()
    elif MODEL_TYPE == 'cnn1d_legacy':
        # Original Conv1D version (may have EXPAND_DIMS issues on ESP32)
        classifier.build_cnn1d_model()
    else:
        classifier.build_dnn_model()
    
    classifier.model.summary()
    
    print("\nTraining model...")
    history = classifier.train(
        X_train, y_train,
        X_test, y_test,  # Using test as validation for simplicity
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        model_type=MODEL_TYPE
    )
    
    # Evaluate
    print("\nEvaluating model...")
    metrics, y_pred = classifier.evaluate(X_test, y_test)
    
    # Save model
    model_path = f"{MODEL_DIR}/pollution_classifier_{MODEL_TYPE}.h5"
    classifier.save_model(model_path)
    
    # Save metrics
    metrics_path = f"{MODEL_DIR}/metrics_{MODEL_TYPE}.json"
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\nTraining complete! Model saved to {model_path}")

if __name__ == '__main__':
    import pandas as pd
    main()
