# Step-by-Step Development Guide

## Complete Development Workflow

### Phase 1: Environment Setup (Day 1)

#### 1.1 Python Environment
```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

#### 1.2 Arduino/ESP32 Setup
1. Install Arduino IDE
2. Add ESP32 board support (see embedded/README.md)
3. Install TensorFlow Lite Micro library
4. Test ESP32 connection

#### 1.3 Dataset Download
1. Download datasets from Kaggle:
   - Air Quality Dataset: https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india
   - Gas Sensor Array Drift Dataset: https://www.kaggle.com/datasets/uciml/gas-sensor-array-drift-dataset
   - Air Pollution Forecasting Dataset: https://www.kaggle.com/datasets/sogun3/air-pollution-dataset

2. Place datasets in `data/` directory

### Phase 2: Data Preprocessing (Day 2-3)

#### 2.1 Data Exploration
```bash
# Open Jupyter notebook
jupyter notebook notebooks/data_exploration.ipynb
```

- Explore dataset structure
- Check for missing values
- Visualize distributions
- Understand feature relationships

#### 2.2 Data Preprocessing
```python
from src.preprocessing.data_loader import AirQualityDataLoader

loader = AirQualityDataLoader('data')
df = loader.load_kaggle_dataset('data/air_quality.csv')
data = loader.prepare_training_data(df, test_size=0.2, sequence_length=10)
```

**Key Steps:**
1. Load raw dataset
2. Handle missing values
3. Calculate AQI from sensor readings
4. Create pollution level labels (Good, Moderate, Poor, Hazardous)
5. Normalize features
6. Create sequences for time-series classification
7. Split into train/test sets

### Phase 3: Model Training (Day 4-5)

#### 3.1 Train Base Model
```bash
python src/training/train_model.py
```

Or use the training script directly:
```python
from src.training.train_model import PollutionClassifier
from src.preprocessing.data_loader import AirQualityDataLoader

# Load data
loader = AirQualityDataLoader('data')
data = loader.prepare_training_data(df, test_size=0.2)

# Build and train model
classifier = PollutionClassifier(
    input_shape=(data['X_train'].shape[1], data['X_train'].shape[2]),
    num_classes=4
)

# Choose model type: 'dnn' or 'cnn1d'
classifier.build_dnn_model()  # or build_cnn1d_model()

# Train
history = classifier.train(
    data['X_train'], data['y_train'],
    data['X_test'], data['y_test'],
    epochs=100,
    batch_size=32
)

# Evaluate
metrics, y_pred = classifier.evaluate(data['X_test'], data['y_test'])

# Save
classifier.save_model('models/pollution_classifier.h5')
```

#### 3.2 Model Evaluation
- Check accuracy, precision, recall, F1-score
- Analyze confusion matrix
- Identify misclassifications
- Adjust model architecture if needed

### Phase 4: TinyML Optimization (Day 6)

#### 4.1 Quantization
```bash
python src/optimization/tinyml_optimizer.py models/pollution_classifier.h5 --quantize
```

This will:
1. Load trained model
2. Apply INT8 quantization
3. Convert to TensorFlow Lite format
4. Generate `model_data.h` for ESP32

#### 4.2 Pruning (Optional)
```bash
python src/optimization/tinyml_optimizer.py models/pollution_classifier.h5 --quantize --prune
```

**Optimization Goals:**
- Model size < 50 KB
- Inference time < 100ms
- Accuracy drop < 5%

Verification Checklist:
Datasets: ✅ All 3 Downloaded & Verified (Air Quality, Forecasting, Gas Sensor).
Accuracy: ✅ CNN Model (better than DNN) trained on Real Data (29k+ samples).
Optimization: ✅ INT8 Quantization successfully applied for ESP32.
Deployment: ✅ embedded/pollution_monitor.ino and model_data.h are created and ready.
Final Step for You: Connect your ESP32 to your PC, open embedded/pollution_monitor.ino in Arduino IDE, and hit Upload! 🚀