"""
Audio Feature Extraction for Emotion Recognition
Uses MFCC-only features and standardizes frame length for CNN input.
"""

import numpy as np
import librosa
import os
from pathlib import Path

class AudioFeatureExtractor:
    """Extract MFCC features from audio files."""
    
    def __init__(self, sr=22050, n_mfcc=40, max_pad_len=173, hop_length=512):
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.max_pad_len = max_pad_len
        self.hop_length = hop_length

    def extract_mfcc_features(self, audio_path):
        """Extract MFCC frames and pad/truncate to a fixed length."""
        try:
            y, sr = librosa.load(audio_path, sr=self.sr)
            if y is None or len(y) == 0:
                return None

            mfcc = librosa.feature.mfcc(
                y=y,
                sr=sr,
                n_mfcc=self.n_mfcc,
                hop_length=self.hop_length
            )
            mfcc = self._pad_or_truncate(mfcc)
            return mfcc.T
        except Exception as e:
            print(f"Error extracting MFCC from {audio_path}: {e}")
            return None

    def _pad_or_truncate(self, feature_matrix):
        n_mfcc, n_frames = feature_matrix.shape
        if n_frames < self.max_pad_len:
            pad_width = self.max_pad_len - n_frames
            return np.pad(feature_matrix, ((0, 0), (0, pad_width)), mode='constant')
        return feature_matrix[:, : self.max_pad_len]

    def extract_all_features(self, audio_path):
        """Extract MFCC features for downstream training/inference."""
        return self.extract_mfcc_features(audio_path)


def load_audio_data(data_dir, extractor=None):
    """Load audio dataset from a directory of emotion subfolders."""
    if extractor is None:
        extractor = AudioFeatureExtractor()
    
    X, y = [], []
    emotion_to_label = {}
    label_count = 0
    
    emotions_dir = Path(data_dir)
    
    for emotion_folder in sorted(emotions_dir.iterdir()):
        if emotion_folder.is_dir():
            emotion_name = emotion_folder.name
            emotion_to_label[emotion_name] = label_count
            
            audio_files = list(emotion_folder.glob('*.wav')) + \
                         list(emotion_folder.glob('*.mp3')) + \
                         list(emotion_folder.glob('*.flac'))
            
            print(f"Loading {emotion_name}: {len(audio_files)} files")
            
            for audio_file in audio_files:
                features = extractor.extract_all_features(str(audio_file))
                if features is not None:
                    X.append(features)
                    y.append(label_count)
            
            label_count += 1
    
    return np.array(X), np.array(y), emotion_to_label

if __name__ == "__main__":
    print("Audio Feature Extractor - Test Mode")
    print("=" * 50)
    
    extractor = AudioFeatureExtractor()
    test_audio = "test_audio.wav"
    if os.path.exists(test_audio):
        features = extractor.extract_all_features(test_audio)
        print(f"Feature tensor shape: {features.shape}")
    else:
        print("No test audio file found. Create a sample audio file to test.")
