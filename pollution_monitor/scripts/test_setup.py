#!/usr/bin/env python
"""
Test script to verify project setup and dependencies
"""

import sys
from pathlib import Path

def test_imports():
    """Test if all required packages are installed"""
    print("Testing Python package imports...")
    
    packages = {
        'tensorflow': 'TensorFlow',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'sklearn': 'Scikit-learn',
        'matplotlib': 'Matplotlib',
    }
    
    failed = []
    for package, name in packages.items():
        try:
            __import__(package)
            print(f"  ✅ {name}")
        except ImportError:
            print(f"  ❌ {name} - NOT INSTALLED")
            failed.append(name)
    
    return len(failed) == 0

def test_project_structure():
    """Test if project structure is correct"""
    print("\nTesting project structure...")
    
    required_dirs = [
        'data',
        'models',
        'notebooks',
        'src',
        'src/preprocessing',
        'src/training',
        'src/optimization',
        'src/utils',
        'embedded',
        'scripts'
    ]
    
    missing = []
    for dir_path in required_dirs:
        if Path(dir_path).exists():
            print(f"  ✅ {dir_path}/")
        else:
            print(f"  ❌ {dir_path}/ - MISSING")
            missing.append(dir_path)
    
    return len(missing) == 0

def test_source_files():
    """Test if key source files exist"""
    print("\nTesting source files...")
    
    required_files = [
        'src/preprocessing/data_loader.py',
        'src/training/train_model.py',
        'src/optimization/tinyml_optimizer.py',
        'src/utils/config.py',
        'src/utils/label_encoder.py',
        'embedded/pollution_monitor.ino',
        'scripts/run_training.py',
        'scripts/run_optimization.py'
    ]
    
    missing = []
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"  ✅ {file_path}")
        else:
            print(f"  ❌ {file_path} - MISSING")
            missing.append(file_path)
    
    return len(missing) == 0

def test_module_imports():
    """Test if project modules can be imported"""
    print("\nTesting project module imports...")
    
    # Add project root to path
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))
    
    modules = [
        ('src.utils.label_encoder', 'PollutionLabelEncoder'),
        ('src.preprocessing.data_loader', 'AirQualityDataLoader'),
    ]
    
    failed = []
    for module_path, class_name in modules:
        try:
            module = __import__(module_path, fromlist=[class_name])
            getattr(module, class_name)
            print(f"  ✅ {module_path}.{class_name}")
        except Exception as e:
            print(f"  ❌ {module_path}.{class_name} - ERROR: {e}")
            failed.append(module_path)
    
    return len(failed) == 0

def main():
    print("=" * 60)
    print("Project Setup Verification")
    print("=" * 60)
    
    results = []
    
    # Run tests
    results.append(("Python Packages", test_imports()))
    results.append(("Project Structure", test_project_structure()))
    results.append(("Source Files", test_source_files()))
    results.append(("Module Imports", test_module_imports()))
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    all_passed = True
    for test_name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{test_name}: {status}")
        if not passed:
            all_passed = False
    
    print("=" * 60)
    
    if all_passed:
        print("\n🎉 All tests passed! Project is ready to use.")
        print("\nNext steps:")
        print("  1. Download datasets to data/ directory")
        print("  2. Run: python scripts/run_training.py")
        print("  3. Follow QUICK_START.md for detailed instructions")
    else:
        print("\n⚠️  Some tests failed. Please fix the issues above.")
        print("\nTroubleshooting:")
        print("  1. Install missing packages: pip install -r requirements.txt")
        print("  2. Check project structure matches expected layout")
        print("  3. Verify all source files are present")
    
    return all_passed

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
