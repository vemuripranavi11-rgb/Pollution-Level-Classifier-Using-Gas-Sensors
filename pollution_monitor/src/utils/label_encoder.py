"""
Label encoding for pollution levels
"""

import numpy as np

class PollutionLabelEncoder:
    """Encodes pollution levels to numeric labels"""
    
    LABELS = ['Good', 'Satisfactory', 'Moderate', 'Poor', 'Very Poor', 'Severe']
    LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}
    ID_TO_LABEL = {idx: label for idx, label in enumerate(LABELS)}
    
    @classmethod
    def encode(cls, pollution_level):
        """Convert pollution level string to numeric label"""
        return cls.LABEL_TO_ID.get(pollution_level, 0)
    
    @classmethod
    def decode(cls, label_id):
        """Convert numeric label to pollution level string"""
        return cls.ID_TO_LABEL.get(label_id, 'Good')
    
    @classmethod
    def get_num_classes(cls):
        """Get number of pollution level classes"""
        return len(cls.LABELS)
    
    @classmethod
    def classify_from_aqi(cls, aqi_value):
        """
        Classify pollution level from AQI value
        Based on standard AQI ranges
        """
        if aqi_value <= 50:
            return 'Good'
        elif aqi_value <= 100:
            return 'Satisfactory'
        elif aqi_value <= 200:
            return 'Moderate'
        elif aqi_value <= 300:
            return 'Poor'
        elif aqi_value <= 400:
            return 'Very Poor'
        else:
            return 'Severe'
