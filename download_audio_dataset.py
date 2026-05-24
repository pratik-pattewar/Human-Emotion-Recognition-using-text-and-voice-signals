"""
Download RAVDESS Audio Dataset for Emotion Recognition
RAVDESS: Ryerson Audio-Visual Database of Emotional Speech and Song
Website: https://zenodo.org/record/1188976

Emotions: 0=neutral, 1=calm, 2=happy, 3=sad, 4=angry, 5=fearful, 6=disgust, 7=surprised
For this project, we'll map to: neutral, angry, disgust, fear, happy, sad, surprise (excluding calm)
"""

import os
import urllib.request
import zipfile
import shutil
from pathlib import Path

def download_ravdess():
    """Download RAVDESS dataset from Zenodo"""
    print("Downloading RAVDESS Audio Dataset...")
    print("This is a large dataset (~26 GB). Please ensure you have sufficient disk space.")
    
    # RAVDESS dataset URLs (Actor 01-24 speech only)
    base_urls = [
        "https://zenodo.org/record/1188976/files/Actor_01.zip",
        "https://zenodo.org/record/1188976/files/Actor_02.zip",
        # Add more as needed - full dataset has 24 actors
    ]
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    audio_dir = os.path.join(base_dir, "data", "audio", "raw")
    os.makedirs(audio_dir, exist_ok=True)
    
    for url in base_urls:
        try:
            filename = url.split('/')[-1]
            filepath = os.path.join(audio_dir, filename)
            
            print(f"Downloading {filename}...")
            urllib.request.urlretrieve(url, filepath)
            
            print(f"Extracting {filename}...")
            with zipfile.ZipFile(filepath, 'r') as zip_ref:
                zip_ref.extractall(audio_dir)
            
            os.remove(filepath)
            print(f"✓ Completed {filename}")
            
        except Exception as e:
            print(f"✗ Error downloading {filename}: {e}")

def organize_ravdess():
    """Organize downloaded RAVDESS files into emotion folders"""
    print("\nOrganizing audio files by emotion...")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_dir = os.path.join(base_dir, "data", "audio", "raw")
    train_dir = os.path.join(base_dir, "data", "audio", "train")
    
    # RAVDESS filename format: Actor_XX_Emotion_YY_Intensity_ZZ_Statements_AA_Repetition_BB_Gender_CC.wav
    # Emotion: 01=neutral, 02=calm, 03=happy, 04=sad, 05=angry, 06=fearful, 07=disgust, 08=surprised
    
    emotion_map = {
        '01': 'neutral',
        '02': 'calm',
        '03': 'happy',
        '04': 'sad',
        '05': 'angry',
        '06': 'fear',
        '07': 'disgust',
        '08': 'surprised'
    }
    
    # Create emotion folders (excluding calm)
    for emotion in ['neutral', 'angry', 'disgust', 'fear', 'happy', 'sad', 'surprised']:
        emotion_path = os.path.join(train_dir, emotion)
        os.makedirs(emotion_path, exist_ok=True)
    
    # Find and organize audio files
    for actor_folder in os.listdir(raw_dir):
        actor_path = os.path.join(raw_dir, actor_folder)
        if os.path.isdir(actor_path):
            for filename in os.listdir(actor_path):
                if filename.endswith('.wav'):
                    # Parse emotion from filename
                    parts = filename.split('_')
                    if len(parts) >= 3:
                        emotion_code = parts[2]
                        if emotion_code in emotion_map:
                            emotion_name = emotion_map[emotion_code]
                            if emotion_name != 'calm':  # Skip calm emotion
                                src = os.path.join(actor_path, filename)
                                dst = os.path.join(train_dir, emotion_name, filename)
                                shutil.copy2(src, dst)
                                print(f"✓ Organized: {filename} → {emotion_name}")

def setup_tess_alternative():
    """Alternative: Setup for TESS dataset (smaller, free alternative)
    TESS: Toronto Emotional Speech Set
    Download from: https://tspace.library.utoronto.ca/handle/1807/24602
    """
    print("\n=== Alternative: TESS Dataset ===")
    print("If RAVDESS is too large, consider TESS:")
    print("1. Download from: https://tspace.library.utoronto.ca/handle/1807/24602")
    print("2. Extract to: data/audio/train/")
    print("3. TESS includes: angry, disgust, fear, happy, neutral, ps (pleasant surprise), sad")

if __name__ == "__main__":
    print("=" * 60)
    print("AUDIO DATASET SETUP")
    print("=" * 60)
    
    print("\nOptions:")
    print("1. Download RAVDESS (recommended, ~26 GB)")
    print("2. Setup TESS (alternative, smaller)")
    print("3. Skip (add your own audio files)")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == "1":
        download_ravdess()
        organize_ravdess()
        print("\n✓ RAVDESS setup complete!")
    elif choice == "2":
        setup_tess_alternative()
    else:
        print("Skipped. You can add audio files manually to data/audio/train/")
    
    print("\nNext steps:")
    print("- Organize audio files in: data/audio/train/<emotion>/")
    print("- Run: python train_audio_model.py")
