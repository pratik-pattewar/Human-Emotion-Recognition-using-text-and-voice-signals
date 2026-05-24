#!/usr/bin/env python
"""
Quick Setup Script for Multimodal Emotion Detection System
Handles environment setup and dataset preparation
"""

import os
import sys
import subprocess
from pathlib import Path

def print_header(text):
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)

def check_python_version():
    """Verify Python version"""
    print_header("Checking Python Version")
    version = sys.version_info
    print(f"Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("⚠️  Warning: Python 3.8+ is recommended")
    else:
        print("✓ Python version OK")

def install_requirements():
    """Install required packages"""
    print_header("Installing Requirements")
    
    req_file = "requirements.txt"
    if not os.path.exists(req_file):
        print(f"✗ {req_file} not found")
        return False
    
    try:
        print("Installing packages...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", req_file])
        print("✓ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error installing requirements: {e}")
        return False

def create_directory_structure():
    """Create necessary directory structure"""
    print_header("Creating Directory Structure")
    
    directories = [
        "data/audio/train",
        "data/audio/test", 
        "data/audio/raw",
        "models",
        "static",
        "web"
    ]
    
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created: {dir_path}")

def create_emotion_folders():
    """Create emotion subdirectories"""
    print_header("Creating Emotion Folders")
    
    emotions = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprised"]
    
    for split in ["train", "test"]:
        for emotion in emotions:
            dir_path = f"data/audio/{split}/{emotion}"
            Path(dir_path).mkdir(parents=True, exist_ok=True)
            print(f"✓ Created: {dir_path}")

def display_next_steps():
    """Display next steps"""
    print_header("Setup Complete! Next Steps")
    
    print("""
1. DOWNLOAD AUDIO DATASET:
   
   Option A - RAVDESS (Full, ~26GB):
   $ python download_audio_dataset.py
   
   Option B - TESS (Small, ~3.2GB):
   - Download from: https://tspace.library.utoronto.ca/handle/1807/24602
   - Extract to: data/audio/train/
   
   Option C - Your own audio files:
   - Place audio files in: data/audio/train/<emotion>/

2. TRAIN AUDIO MODEL (Optional):
   $ python train_audio_model.py

3. MOVE EXISTING IMAGE DATA:
   - Move facial emotion images to train/ and test/ folders
   - Organize by emotion folders

4. START THE APPLICATION:
   $ python app.py
   
   Or for training:
   $ python train.py

5. CHECK THE DOCUMENTATION:
   - AUDIO_SETUP.md - Detailed audio dataset setup
   - README.md - Project overview
""")

def verify_installation():
    """Verify key packages are installed"""
    print_header("Verifying Installation")
    
    packages = {
        'tensorflow': 'TensorFlow',
        'opencv': 'OpenCV',
        'librosa': 'Librosa (Audio)',
        'flask': 'Flask',
        'numpy': 'NumPy',
        'pandas': 'Pandas'
    }
    
    for pkg, name in packages.items():
        try:
            __import__(pkg)
            print(f"✓ {name}")
        except ImportError:
            print(f"⚠️  {name} not found - may need manual installation")

def main():
    """Main setup flow"""
    print("\n" + "=" * 70)
    print("  MULTIMODAL EMOTION DETECTION - SETUP WIZARD")
    print("=" * 70)
    print("\nThis script will set up your project environment.")
    print("Press Ctrl+C to cancel at any time.\n")
    
    try:
        # Check Python
        check_python_version()
        
        # Install requirements
        if not install_requirements():
            print("\n⚠️  Some packages may have failed to install.")
            print("You can try installing them manually later.")
        
        # Create directories
        create_directory_structure()
        create_emotion_folders()
        
        # Verify
        verify_installation()
        
        # Display next steps
        display_next_steps()
        
        print_header("Setup Wizard Complete!")
        print("✓ Your environment is ready!")
        
    except KeyboardInterrupt:
        print("\n\n✗ Setup cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Error during setup: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
