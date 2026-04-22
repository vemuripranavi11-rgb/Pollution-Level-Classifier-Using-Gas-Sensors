#!/usr/bin/env python
"""
Model optimization script - Converts trained model to TinyML format
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.optimization.tinyml_optimizer import optimize_model

def main():
    parser = argparse.ArgumentParser(description='Optimize model for TinyML deployment')
    parser.add_argument('model_path', type=str, help='Path to trained model (.h5 file)')
    parser.add_argument('--quantize', action='store_true', help='Apply quantization')
    parser.add_argument('--prune', action='store_true', help='Apply pruning')
    parser.add_argument('--quantization-type', type=str, default='int8', 
                       choices=['int8', 'float16'], help='Quantization type')
    parser.add_argument('--output-dir', type=str, default='models', 
                       help='Output directory for optimized models')
    
    args = parser.parse_args()
    
    # Check if model exists
    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"Error: Model file not found: {model_path}")
        sys.exit(1)
    
    print("=" * 60)
    print("TinyML Model Optimization")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Quantization: {args.quantize} ({args.quantization_type if args.quantize else 'None'})")
    print(f"Pruning: {args.prune}")
    print("=" * 60)
    
    # Optimize model
    try:
        tflite_path, header_path, size_kb = optimize_model(
            str(model_path),
            output_dir=args.output_dir,
            quantize=args.quantize,
            quantization_type=args.quantization_type,
            apply_pruning_flag=args.prune
        )
        
        print(f"\n{'=' * 60}")
        print("Optimization Complete!")
        print(f"{'=' * 60}")
        print(f"TensorFlow Lite model: {tflite_path}")
        print(f"Model header file: {header_path}")
        print(f"Model size: {size_kb:.2f} KB")
        print(f"\nNext step: Copy {header_path} to embedded/ directory")
        print(f"  and include it in your Arduino code")
        
    except Exception as e:
        print(f"\nError during optimization: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
