"""
Configuration file for pollution level classification system
"""

# Pollution level thresholds (based on AQI standards)
POLLUTION_THRESHOLDS = {
    'Good': {'max': 50},
    'Moderate': {'min': 51, 'max': 100},
    'Poor': {'min': 101, 'max': 200},
    'Hazardous': {'min': 201}
}

# Sensor configuration
SENSOR_PINS = {
    'MQ2': {'analog': 34, 'digital': 35},  # ESP32 GPIO pins
    'MQ135': {'analog': 32, 'digital': 33},
    'DHT': {'data': 4}  # Optional temperature/humidity
}

# LED pins
LED_PINS = {
    'GREEN': 25,
    'YELLOW': 26,
    'RED': 27
}

# Buzzer pin
BUZZER_PIN = 14

# Model configuration
MODEL_CONFIG = {
    'input_features': 4,  # MQ2, MQ135, temperature, humidity
    'num_classes': 4,  # Good, Moderate, Poor, Hazardous
    'sequence_length': 10,  # Sliding window size
    'batch_size': 32,
    'epochs': 100,
    'learning_rate': 0.001
}

# TinyML optimization
TINYML_CONFIG = {
    'quantization': 'int8',
    'pruning_sparsity': 0.5,  # 50% sparsity
    'target_size_kb': 50  # Target model size in KB
}
