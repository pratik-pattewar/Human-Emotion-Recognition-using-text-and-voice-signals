"""
Train Audio Emotion Recognition Model
Uses extracted audio features to train a CNN/DNN classifier
"""

import os
import numpy as np
from pathlib import Path
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

from audio_features import load_audio_data, AudioFeatureExtractor

class AudioEmotionModel:
    def __init__(self, num_emotions=7):
        self.num_emotions = num_emotions
        self.model = None
        self.scaler = StandardScaler()
        self.emotion_labels = {}
    
    def build_model(self, input_shape):
        """Build CNN model for audio emotion recognition on MFCC frames."""
        model = Sequential([
            Conv1D(64, kernel_size=3, activation='relu', padding='same', input_shape=input_shape),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.2),

            Conv1D(128, kernel_size=3, activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.3),

            Conv1D(256, kernel_size=3, activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.3),

            Flatten(),
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(0.4),
            Dense(self.num_emotions, activation='softmax')
        ])

        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        return model
    
    def train(self, X, y, validation_split=0.2, epochs=50, batch_size=32):
        """Train the model"""
        print("Preprocessing data...")

        X_flat = X.reshape(X.shape[0], -1)
        X_scaled_flat = self.scaler.fit_transform(X_flat)
        X_scaled = X_scaled_flat.reshape(X.shape)

        y_cat = to_categorical(y, num_classes=self.num_emotions)
        X_train, X_val, y_train, y_val = train_test_split(
            X_scaled, y_cat, test_size=validation_split, random_state=42
        )

        print(f"Training data shape: {X_train.shape}")
        print(f"Validation data shape: {X_val.shape}")

        print("Building model...")
        self.model = self.build_model(input_shape=(X_train.shape[1], X_train.shape[2]))
        self.model.summary()

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7),
            ModelCheckpoint('models/audio_emotion_model.h5', monitor='val_accuracy', save_best_only=True)
        ]

        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )

        return history
    
    def evaluate(self, X, y):
        """Evaluate model"""
        X_flat = X.reshape(X.shape[0], -1)
        X_scaled_flat = self.scaler.transform(X_flat)
        X_scaled = X_scaled_flat.reshape(X.shape)
        y_cat = to_categorical(y, num_classes=self.num_emotions)

        loss, accuracy = self.model.evaluate(X_scaled, y_cat, verbose=0)
        print(f"Evaluation - Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")

        return accuracy
    
    def predict(self, audio_path):
        """Predict emotion from audio file"""
        extractor = AudioFeatureExtractor()
        features = extractor.extract_all_features(audio_path)

        if features is None:
            return None

        X_flat = features.reshape(1, -1)
        X_scaled_flat = self.scaler.transform(X_flat)
        X_scaled = X_scaled_flat.reshape(1, features.shape[0], features.shape[1])

        prediction = self.model.predict(X_scaled, verbose=0)
        emotion_idx = np.argmax(prediction[0])
        confidence = float(prediction[0][emotion_idx])

        label_to_emotion = {v: k for k, v in self.emotion_labels.items()}
        emotion = label_to_emotion.get(emotion_idx, "neutral")

        return emotion, confidence
    
    def save_model(self, model_path='models/audio_emotion_model.h5', 
                   scaler_path='models/audio_scaler.pkl',
                   labels_path='models/audio_labels.pkl'):
        """Save model and preprocessing objects"""
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        self.model.save(model_path)
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        with open(labels_path, 'wb') as f:
            pickle.dump(self.emotion_labels, f)
        
        print(f"✓ Model saved to {model_path}")
        print(f"✓ Scaler saved to {scaler_path}")
        print(f"✓ Labels saved to {labels_path}")
    
    def load_model(self, model_path='models/audio_emotion_model.h5',
                   scaler_path='models/audio_scaler.pkl',
                   labels_path='models/audio_labels.pkl'):
        """Load model and preprocessing objects"""
        from tensorflow.keras.models import load_model
        
        self.model = load_model(model_path)
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        with open(labels_path, 'rb') as f:
            self.emotion_labels = pickle.load(f)
        
        print(f"✓ Model loaded from {model_path}")

def main():
    print("=" * 60)
    print("AUDIO EMOTION RECOGNITION - TRAINING")
    print("=" * 60)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    train_dir = os.path.join(base_dir, "data", "audio", "train")
    
    if not os.path.exists(train_dir):
        print(f"Error: Training data directory not found at {train_dir}")
        print("Please download audio dataset first using: python download_audio_dataset.py")
        return
    
    # Load data
    print("\nLoading audio data...")
    X, y, emotion_to_label = load_audio_data(train_dir)
    
    if len(X) == 0:
        print("No audio files found. Please add audio files to data/audio/train/<emotion>/")
        return
    
    print(f"✓ Loaded {len(X)} audio samples")
    print(f"✓ Emotions: {emotion_to_label}")
    print(f"✓ Feature shape: {X.shape}")
    
    # Train model
    model = AudioEmotionModel(num_emotions=len(emotion_to_label))
    model.emotion_labels = emotion_to_label
    
    history = model.train(X, y, epochs=50, batch_size=32)
    
    # Save model
    model.save_model()
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)

if __name__ == "__main__":
    main()
