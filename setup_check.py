"""
Setup verification script
Checks if the project is properly configured
"""

import sys
from pathlib import Path

def check_python():
    """Check Python version."""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("✗ Python 3.8+ required")
        return False
    print("✓ Python version OK")
    return True

def check_dependencies():
    """Check if dependencies are installed."""
    required = {
        'torch': 'PyTorch',
        'ultralytics': 'Ultralytics YOLO',
        'cv2': 'OpenCV',
        'numpy': 'NumPy',
        'PIL': 'Pillow',
        'matplotlib': 'Matplotlib'
    }
    
    missing = []
    for module, name in required.items():
        try:
            __import__(module)
            print(f"✓ {name} installed")
        except ImportError:
            print(f"✗ {name} NOT installed")
            missing.append(name)
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    return True

def check_structure():
    """Check project structure."""
    required_files = [
        'src/train.py',
        'src/evaluate.py',
        'src/detect.py',
        'src/utils.py',
        'config.yaml',
        'requirements.txt'
    ]
    
    required_dirs = [
        'src',
        'report'
    ]
    
    all_ok = True
    
    print("\nChecking project structure...")
    for file in required_files:
        if Path(file).exists():
            print(f"✓ {file}")
        else:
            print(f"✗ {file} missing")
            all_ok = False
    
    for dir in required_dirs:
        if Path(dir).exists():
            print(f"✓ {dir}/ directory")
        else:
            print(f"✗ {dir}/ directory missing")
            all_ok = False
    
    return all_ok

def check_dataset():
    """Check if dataset is set up."""
    data_path = Path('data')
    if not data_path.exists():
        print("\n⚠ Dataset directory not found")
        print("  Dataset is optional for demo (uses pre-trained weights)")
        print("  For training, download from Kaggle and setup according to DATASET_SETUP.md")
        return False
    
    required_dirs = [
        'data/images/train',
        'data/images/val',
        'data/labels/train',
        'data/labels/val'
    ]
    
    all_exist = True
    for dir_path in required_dirs:
        if Path(dir_path).exists():
            # Count files
            files = list(Path(dir_path).iterdir())
            if 'images' in dir_path:
                files = [f for f in files if f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
            else:
                files = [f for f in files if f.suffix == '.txt']
            print(f"✓ {dir_path} ({len(files)} files)")
        else:
            print(f"✗ {dir_path} missing")
            all_exist = False
    
    return all_exist

def main():
    print("="*60)
    print("Traffic Vehicle Detection - Setup Check")
    print("="*60)
    
    checks = []
    
    print("\n1. Python Version:")
    checks.append(check_python())
    
    print("\n2. Dependencies:")
    checks.append(check_dependencies())
    
    print("\n3. Project Structure:")
    checks.append(check_structure())
    
    print("\n4. Dataset:")
    dataset_ok = check_dataset()
    checks.append(True)  # Dataset is optional
    
    print("\n" + "="*60)
    if all(checks):
        print("✓ Setup is complete!")
        print("\nYou can now:")
        print("  - Run demo: python demo.py <image_path>")
        if dataset_ok:
            print("  - Train model: python src/train.py")
            print("  - Evaluate: python src/evaluate.py")
        else:
            print("  - Setup dataset for training (see DATASET_SETUP.md)")
    else:
        print("⚠ Setup incomplete")
        print("\nNext steps:")
        if not checks[0]:
            print("  - Install Python 3.8+")
        if not checks[1]:
            print("  - Install dependencies: pip install -r requirements.txt")
        if not checks[2]:
            print("  - Check project files are present")
        if not dataset_ok:
            print("  - Setup dataset (optional for demo): see DATASET_SETUP.md")
    print("="*60)

if __name__ == "__main__":
    main()

