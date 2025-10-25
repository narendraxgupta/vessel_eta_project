#!/usr/bin/env python
"""
Comprehensive test script for the Vessel ETA Prediction project
"""
import sys
from pathlib import Path

def test_imports():
    """Test all required imports"""
    print("\n" + "="*60)
    print("STEP 1: Testing Imports")
    print("="*60)
    
    imports = [
        ("pandas", "pd"),
        ("numpy", "np"),
        ("sklearn", "scikit-learn"),
        ("xgboost", "xgboost"),
        ("joblib", "joblib"),
        ("yaml", "pyyaml"),
        ("streamlit", "streamlit"),
        ("folium", "folium"),
    ]
    
    failed = []
    for module, package in imports:
        try:
            __import__(module)
            print(f"  ✓ {package}")
        except ImportError as e:
            print(f"  ✗ {package}: {e}")
            failed.append(package)
    
    if failed:
        print(f"\n❌ Missing packages: {', '.join(failed)}")
        print("   Run: python -m pip install -r requirements.txt")
        return False
    
    print("\n✓ All imports successful!")
    return True

def test_file_structure():
    """Test required files and directories exist"""
    print("\n" + "="*60)
    print("STEP 2: Testing File Structure")
    print("="*60)
    
    required_files = [
        "requirements.txt",
        "README.md",
        "configs/baseline.yaml",
        "configs/gru.yaml",
        "src/__init__.py",
        "src/data_prep.py",
        "src/features.py",
        "src/train.py",
        "src/evaluate.py",
        "src/models.py",
        "demo/streamlit_app.py",
    ]
    
    required_dirs = [
        "src",
        "configs",
        "demo",
        "demo_data",
    ]
    
    missing = []
    
    for file in required_files:
        if Path(file).exists():
            print(f"  ✓ {file}")
        else:
            print(f"  ✗ {file} (missing)")
            missing.append(file)
    
    for dir in required_dirs:
        if Path(dir).exists() and Path(dir).is_dir():
            print(f"  ✓ {dir}/")
        else:
            print(f"  ✗ {dir}/ (missing)")
            missing.append(dir)
    
    if missing:
        print(f"\n❌ Missing files/directories: {len(missing)}")
        return False
    
    print("\n✓ All required files present!")
    return True

def test_data_pipeline():
    """Test if data files are present"""
    print("\n" + "="*60)
    print("STEP 3: Testing Data Pipeline")
    print("="*60)
    
    # Check for sample data
    if not Path("demo_data/sample_ais.csv").exists():
        print("  ✗ demo_data/sample_ais.csv not found")
        print("    Please add sample AIS data to demo_data/sample_ais.csv")
        return False
    else:
        print("  ✓ demo_data/sample_ais.csv exists")
    
    # Check for processed data
    if Path("data/clean.parquet").exists():
        print("  ✓ data/clean.parquet exists")
    else:
        print("  ⚠ data/clean.parquet not found (run data_prep)")
    
    if Path("data/feat.parquet").exists():
        print("  ✓ data/feat.parquet exists")
    else:
        print("  ⚠ data/feat.parquet not found (run features)")
    
    return True

def test_models():
    """Test if trained models are present"""
    print("\n" + "="*60)
    print("STEP 4: Testing Trained Models")
    print("="*60)
    
    model_files = [
        "artifacts/dest_xgb.ckpt",
        "artifacts/dest_dummy.ckpt",
        "artifacts/eta_xgb.ckpt",
        "artifacts/dest_labels.pkl",
    ]
    
    found_dest = False
    found_eta = False
    found_labels = False
    
    if Path("artifacts/dest_xgb.ckpt").exists():
        print("  ✓ artifacts/dest_xgb.ckpt exists")
        found_dest = True
    elif Path("artifacts/dest_dummy.ckpt").exists():
        print("  ✓ artifacts/dest_dummy.ckpt exists")
        found_dest = True
    else:
        print("  ✗ No destination model found")
    
    if Path("artifacts/eta_xgb.ckpt").exists():
        print("  ✓ artifacts/eta_xgb.ckpt exists")
        found_eta = True
    else:
        print("  ✗ artifacts/eta_xgb.ckpt not found")
    
    if Path("artifacts/dest_labels.pkl").exists():
        print("  ✓ artifacts/dest_labels.pkl exists")
        found_labels = True
    else:
        print("  ⚠ artifacts/dest_labels.pkl not found")
    
    if not (found_dest and found_eta):
        print("\n⚠ Models not found. To train models, run:")
        print("  python -m src.train --config configs\\baseline.yaml")
        return False
    
    # Try loading models
    try:
        import joblib
        if found_dest:
            dest_path = Path("artifacts/dest_xgb.ckpt") if Path("artifacts/dest_xgb.ckpt").exists() else Path("artifacts/dest_dummy.ckpt")
            dest = joblib.load(dest_path)
            print(f"  ✓ Successfully loaded destination model: {type(dest).__name__}")
        
        if found_eta:
            eta = joblib.load("artifacts/eta_xgb.ckpt")
            print(f"  ✓ Successfully loaded ETA model: {type(eta).__name__}")
        
        if found_labels:
            labels = joblib.load("artifacts/dest_labels.pkl")
            num_labels = len(labels.get("labels", []))
            print(f"  ✓ Successfully loaded {num_labels} destination labels")
    except Exception as e:
        print(f"  ✗ Error loading models: {e}")
        return False
    
    print("\n✓ All models loaded successfully!")
    return True

def test_syntax():
    """Test Python syntax of all source files"""
    print("\n" + "="*60)
    print("STEP 5: Testing Python Syntax")
    print("="*60)
    
    python_files = [
        "src/data_prep.py",
        "src/features.py",
        "src/train.py",
        "src/evaluate.py",
        "src/models.py",
        "demo/streamlit_app.py",
    ]
    
    import py_compile
    failed = []
    
    for file in python_files:
        try:
            py_compile.compile(file, doraise=True)
            print(f"  ✓ {file}")
        except py_compile.PyCompileError as e:
            print(f"  ✗ {file}: {e}")
            failed.append(file)
    
    if failed:
        print(f"\n❌ Syntax errors in {len(failed)} files")
        return False
    
    print("\n✓ All syntax checks passed!")
    return True

def main():
    print("\n" + "="*60)
    print("VESSEL ETA PREDICTION - COMPREHENSIVE TEST SUITE")
    print("="*60)
    
    all_passed = True
    
    # Run all tests
    all_passed &= test_imports()
    all_passed &= test_file_structure()
    all_passed &= test_syntax()
    all_passed &= test_data_pipeline()
    all_passed &= test_models()
    
    # Final summary
    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    
    if all_passed:
        print("✅ ALL TESTS PASSED!")
        print("\nYour project is ready to use. To run the Streamlit app:")
        print("  python -m streamlit run demo\\streamlit_app.py")
    else:
        print("⚠️  SOME TESTS FAILED")
        print("\nPlease fix the issues above before proceeding.")
        print("\nTo set up the project from scratch:")
        print("  1. python -m src.data_prep --input demo_data\\sample_ais.csv --output data\\clean.parquet")
        print("  2. python -m src.features  --input data\\clean.parquet        --output data\\feat.parquet")
        print("  3. python -m src.train     --config configs\\baseline.yaml")
        print("  4. python -m src.evaluate  --test data\\feat.parquet")
        print("  5. python -m streamlit run demo\\streamlit_app.py")
    
    print("="*60 + "\n")
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())
