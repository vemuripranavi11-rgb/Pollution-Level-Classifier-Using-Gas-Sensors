"""
TinyML optimization: quantization and pruning for microcontroller deployment
"""

import tensorflow as tf
import numpy as np
from tensorflow import keras
from tensorflow_model_optimization.sparsity import keras as sparsity
from pathlib import Path

class TinyMLOptimizer:
    """Optimize models for TinyML deployment"""
    
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        
    def load_model(self):
        """Load the trained model"""
        self.model = keras.models.load_model(self.model_path)
        print(f"Loaded model from {self.model_path}")
        return self.model
    
    def apply_pruning(self, model, target_sparsity=0.5, epochs=10):
        """
        Apply magnitude-based pruning to reduce model size
        """
        print(f"Applying pruning with target sparsity: {target_sparsity}")
        
        # Pruning schedule
        pruning_params = {
            'pruning_schedule': sparsity.PolynomialDecay(
                initial_sparsity=0.0,
                final_sparsity=target_sparsity,
                begin_step=0,
                end_step=np.ceil(len(model.input) / 32).astype(np.int32) * epochs
            )
        }
        
        # Apply pruning
        model_for_pruning = sparsity.prune_low_magnitude(model, **pruning_params)
        
        # Recompile
        model_for_pruning.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model_for_pruning
    
    def quantize_to_int8(self, model, representative_dataset):
        """
        Quantize model to INT8 for TensorFlow Lite
        """
        print("Quantizing model to INT8...")
        
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        # Set representative dataset for quantization
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        
        tflite_model = converter.convert()
        
        return tflite_model
    
    def quantize_to_float16(self, model):
        """
        Quantize model to Float16 (less aggressive than INT8)
        """
        print("Quantizing model to Float16...")
        
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        
        tflite_model = converter.convert()
        
        return tflite_model
    
    def check_model_ops(self, tflite_model_bytes):
        """
        Check which operations are used in the TFLite model
        Returns list of operation names
        """
        import flatbuffers
        from tensorflow.lite.python import schema_py_generated as schema_fb
        
        # Parse the model
        model = schema_fb.Model.GetRootAsModel(tflite_model_bytes, 0)
        subgraphs = model.Subgraphs(0)
        operators = subgraphs.Operators()
        
        ops_used = []
        for i in range(operators.Length()):
            op = operators(i)
            op_code_idx = op.OpcodeIndex()
            op_codes = model.OperatorCodes()
            op_code = op_codes(op_code_idx)
            builtin_code = op_code.BuiltinCode()
            
            # Get operation name
            if builtin_code != schema_fb.BuiltinOperator.CUSTOM:
                op_name = schema_fb.BuiltinOperator.Name(builtin_code)
                ops_used.append(op_name)
            else:
                ops_used.append("CUSTOM")
        
        return ops_used
    
    def convert_to_tflite(self, model, quantize=True, quantization_type='int8', 
                          representative_dataset=None):
        """
        Convert model to TensorFlow Lite format
        """
        if quantize:
            if quantization_type == 'int8':
                if representative_dataset is None:
                    raise ValueError("Representative dataset required for INT8 quantization")
                tflite_model = self.quantize_to_int8(model, representative_dataset)
            else:
                tflite_model = self.quantize_to_float16(model)
        else:
            print("Converting to TensorFlow Lite (no quantization)...")
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            tflite_model = converter.convert()
        
        # Check for unsupported operations
        ops_used = self.check_model_ops(tflite_model)
        unsupported_ops = ['EXPAND_DIMS', 'REDUCE_PROD', 'REDUCE_MAX', 'REDUCE_MIN']
        found_unsupported = [op for op in unsupported_ops if op in ops_used]
        
        if found_unsupported:
            print(f"\n⚠️  WARNING: Model contains operations not supported by TFLite Micro:")
            for op in found_unsupported:
                print(f"   - {op}")
            print("\n   These operations may cause errors on ESP32.")
            print("   Consider using build_cnn1d_tflite_micro_compatible() instead of build_cnn1d_model()")
            print("   or modify your model architecture to avoid these operations.\n")
        
        return tflite_model
    
    def strip_pruning(self, pruned_model):
        """Strip pruning wrappers from model"""
        return sparsity.strip_pruning(pruned_model)
    
    def get_model_size(self, model_bytes):
        """Get model size in KB"""
        size_kb = len(model_bytes) / 1024
        return size_kb
    
    def save_tflite_model(self, tflite_model, output_path):
        """Save TensorFlow Lite model"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        size_kb = self.get_model_size(tflite_model)
        print(f"TensorFlow Lite model saved to {output_path}")
        print(f"Model size: {size_kb:.2f} KB")
        
        return size_kb
    
    def convert_for_tflite_micro(self, tflite_model_path, output_header_path):
        """
        Convert TFLite model to C array for TensorFlow Lite Micro
        This creates a .h file that can be included in Arduino code
        """
        print("Converting to TensorFlow Lite Micro format...")
        
        # Read TFLite model
        with open(tflite_model_path, 'rb') as f:
            model_bytes = f.read()
        
        # Convert to C array
        c_array = "const unsigned char model_data[] = {\n"
        for i, byte in enumerate(model_bytes):
            if i % 12 == 0:
                c_array += "  "
            c_array += f"0x{byte:02x},"
            if (i + 1) % 12 == 0:
                c_array += "\n"
            else:
                c_array += " "
        
        if len(model_bytes) % 12 != 0:
            c_array += "\n"
        c_array += "};\n"
        c_array += f"const unsigned int model_data_len = {len(model_bytes)};\n"
        
        # Save header file
        Path(output_header_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_header_path, 'w') as f:
            f.write("#ifndef MODEL_DATA_H\n")
            f.write("#define MODEL_DATA_H\n\n")
            f.write(c_array)
            f.write("\n#endif // MODEL_DATA_H\n")
        
        print(f"Model header file saved to {output_header_path}")
        print(f"Model size: {len(model_bytes)} bytes ({len(model_bytes)/1024:.2f} KB)")

def optimize_model(model_path, output_dir='models', quantize=True, 
                   quantization_type='int8', apply_pruning_flag=False):
    """
    Complete optimization pipeline
    """
    optimizer = TinyMLOptimizer(model_path)
    model = optimizer.load_model()
    
    # Apply pruning if requested
    if apply_pruning_flag:
        print("Applying pruning...")
        model = optimizer.apply_pruning(model, target_sparsity=0.5)
        # Note: In practice, you'd retrain the pruned model
        model = optimizer.strip_pruning(model)
    
    # Convert to TFLite
    representative_dataset = None
    if quantize and quantization_type == 'int8':
        # Create representative dataset (sample from training data)
        # This should be replaced with actual representative data
        def representative_data_gen():
            # Generate sample data matching model input shape
            # Replace this with actual representative samples
            for _ in range(100):
                # Updated to match real dataset features (12 features)
                yield [np.random.randn(1, 10, 12).astype(np.float32)]
        
        representative_dataset = representative_data_gen
    
    tflite_model = optimizer.convert_to_tflite(
        model, 
        quantize=quantize,
        quantization_type=quantization_type,
        representative_dataset=representative_dataset
    )
    
    # Save TFLite model
    tflite_path = f"{output_dir}/pollution_classifier.tflite"
    size_kb = optimizer.save_tflite_model(tflite_model, tflite_path)
    
    # Convert to TFLite Micro format
    header_path = f"{output_dir}/model_data.h"
    optimizer.convert_for_tflite_micro(tflite_path, header_path)
    
    return tflite_path, header_path, size_kb

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python tinyml_optimizer.py <model_path> [--quantize] [--prune]")
        sys.exit(1)
    
    model_path = sys.argv[1]
    quantize = '--quantize' in sys.argv
    prune = '--prune' in sys.argv
    
    optimize_model(model_path, quantize=quantize, apply_pruning_flag=prune)
