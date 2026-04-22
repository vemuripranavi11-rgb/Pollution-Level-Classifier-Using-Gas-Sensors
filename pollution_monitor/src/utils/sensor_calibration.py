"""
Sensor calibration utilities for MQ-2 and MQ-135 sensors
"""

import numpy as np

class SensorCalibrator:
    """Calibration utilities for gas sensors"""
    
    @staticmethod
    def calculate_ro(sensor_readings, rl=10000):
        """
        Calculate R0 (baseline resistance) for sensor calibration
        
        Args:
            sensor_readings: Array of sensor readings in clean air
            rl: Load resistor value in ohms (default 10kΩ)
        
        Returns:
            R0 value for calibration
        """
        # Convert analog readings to resistance
        # Assuming 3.3V supply and 10-bit ADC (4095 max)
        voltages = sensor_readings * (3.3 / 4095.0)
        resistances = ((3.3 - voltages) / voltages) * rl
        
        # R0 is the average resistance in clean air
        r0 = np.mean(resistances)
        
        return r0
    
    @staticmethod
    def resistance_to_ppm(rs, r0, gas_type='CO'):
        """
        Convert sensor resistance ratio to PPM concentration
        
        Args:
            rs: Current sensor resistance
            r0: Baseline resistance in clean air
            gas_type: Type of gas ('CO', 'LPG', 'NO2', 'NH3', etc.)
        
        Returns:
            Estimated PPM concentration
        """
        ratio = rs / r0
        
        # Gas-specific calibration curves (approximate)
        # These values need to be calibrated for your specific sensors
        calibration_curves = {
            'CO': {'a': -0.6, 'b': 0.4},      # MQ-2
            'LPG': {'a': -0.47, 'b': 1.2},    # MQ-2
            'NO2': {'a': -0.42, 'b': 0.4},    # MQ-135
            'NH3': {'a': -0.38, 'b': 0.4},    # MQ-135
            'CO2': {'a': -0.37, 'b': 0.4},    # MQ-135
        }
        
        if gas_type in calibration_curves:
            curve = calibration_curves[gas_type]
            log_ppm = (np.log10(ratio) - curve['b']) / curve['a']
            ppm = 10 ** log_ppm
            return max(0, ppm)  # Ensure non-negative
        
        # Default calculation
        log_ppm = (np.log10(ratio) - 0.4) / -0.6
        ppm = 10 ** log_ppm
        return max(0, ppm)
    
    @staticmethod
    def calibrate_sensor(analog_pin, duration_seconds=300, sample_rate=1):
        """
        Calibrate sensor by measuring in clean air
        
        Args:
            analog_pin: Analog pin number
            duration_seconds: Calibration duration
            sample_rate: Samples per second
        
        Returns:
            R0 calibration value
        """
        import time
        import board
        import analogio
        
        readings = []
        num_samples = duration_seconds * sample_rate
        
        print(f"Calibrating sensor on pin {analog_pin}...")
        print("Place sensor in clean air for calibration")
        
        for i in range(num_samples):
            # Read analog value (adjust based on your microcontroller)
            # This is a placeholder - implement based on your hardware
            # reading = analogio.AnalogIn(board.GPIO{analog_pin}).value
            # readings.append(reading)
            time.sleep(1.0 / sample_rate)
            
            if (i + 1) % 10 == 0:
                print(f"Progress: {i+1}/{num_samples}")
        
        r0 = SensorCalibrator.calculate_ro(np.array(readings))
        print(f"Calibration complete. R0 = {r0:.2f} Ω")
        
        return r0

def calibrate_mq2():
    """Calibrate MQ-2 sensor"""
    print("MQ-2 Sensor Calibration")
    print("=" * 40)
    print("1. Place sensor in clean air")
    print("2. Wait for sensor to stabilize (2-5 minutes)")
    print("3. Run calibration for at least 5 minutes")
    print("4. Record R0 value and update in Arduino code")
    print("=" * 40)
    
    # r0 = SensorCalibrator.calibrate_sensor(analog_pin=34)
    # return r0

def calibrate_mq135():
    """Calibrate MQ-135 sensor"""
    print("MQ-135 Sensor Calibration")
    print("=" * 40)
    print("1. Place sensor in clean air")
    print("2. Wait for sensor to stabilize (2-5 minutes)")
    print("3. Run calibration for at least 5 minutes")
    print("4. Record R0 value and update in Arduino code")
    print("=" * 40)
    
    # r0 = SensorCalibrator.calibrate_sensor(analog_pin=32)
    # return r0
