"""
Model Loading Utility - Load models from code-based formats (JSON, .keras)
Instead of using binary pickle and .h5 files
"""

import json
import os
import numpy as np
from tensorflow.keras.models import load_model as keras_load_model
from sklearn.preprocessing import StandardScaler


class ModelLoader:
    """Load audio emotion models from code-based formats"""
    
    @staticmethod
    def load_emotion_model(model_path: str = 'models/audio_emotion_model.keras'):
        """
        Load the audio emotion model from .keras format
        
        Args:
            model_path: Path to the .keras model file
            
        Returns:
            Loaded Keras model
        """
        if os.path.exists(model_path):
            print(f"✓ Loading model from: {model_path}")
            return keras_load_model(model_path)
        else:
            print(f"✗ Model file not found: {model_path}")
            return None
    
    @staticmethod
    def load_labels(labels_path: str = 'models/audio_labels.json'):
        """
        Load emotion labels from JSON format
        
        Args:
            labels_path: Path to the labels.json file
            
        Returns:
            Dictionary mapping emotion names to indices
        """
        if os.path.exists(labels_path):
            with open(labels_path, 'r') as f:
                labels_dict = json.load(f)
            print(f"✓ Loaded labels from: {labels_path}")
            return labels_dict
        else:
            print(f"✗ Labels file not found: {labels_path}")
            return None
    
    @staticmethod
    def load_scaler(scaler_params_path: str = 'models/audio_scaler_params.json'):
        """
        Load the StandardScaler from JSON parameters
        
        Args:
            scaler_params_path: Path to the scaler_params.json file
            
        Returns:
            Reconstructed StandardScaler object
        """
        if os.path.exists(scaler_params_path):
            with open(scaler_params_path, 'r') as f:
                params = json.load(f)
            
            # Reconstruct StandardScaler
            scaler = StandardScaler()
            scaler.mean_ = np.array(params['mean'])
            scaler.scale_ = np.array(params['scale'])
            scaler.var_ = np.array(params['var'])
            
            print(f"✓ Loaded scaler from: {scaler_params_path}")
            return scaler
        else:
            print(f"✗ Scaler file not found: {scaler_params_path}")
            return None
    
    @staticmethod
    def load_model_architecture(arch_path: str = 'models/audio_emotion_model_architecture.json'):
        """
        Load and display the model architecture from JSON
        
        Args:
            arch_path: Path to the architecture.json file
            
        Returns:
            Dictionary with model architecture
        """
        if os.path.exists(arch_path):
            with open(arch_path, 'r') as f:
                architecture = json.load(f)
            print(f"✓ Loaded architecture from: {arch_path}")
            return architecture
        else:
            print(f"✗ Architecture file not found: {arch_path}")
            return None
    
    @staticmethod
    def load_all_models():
        """Load all models at once"""
        return {
            'model': ModelLoader.load_emotion_model(),
            'labels': ModelLoader.load_labels(),
            'scaler': ModelLoader.load_scaler(),
            'architecture': ModelLoader.load_model_architecture()
        }


if __name__ == '__main__':
    print("=" * 60)
    print("MODEL LOADER - TESTING CODE-BASED FORMATS")
    print("=" * 60)
    
    # Load all models
    print("\nLoading all models...")
    models = ModelLoader.load_all_models()
    
    # Display architecture
    if models['architecture']:
        print("\n✓ Model Architecture Structure:")
        print(f"  - Class name: {models['architecture'].get('class_name', 'N/A')}")
        config = models['architecture'].get('config', {})
        layers = config.get('layers', [])
        print(f"  - Total layers: {len(layers)}")
        print("  - Layer types:")
        for layer in layers:
            layer_config = layer.get('config', {})
            layer_class = layer.get('class_name', 'Unknown')
            layer_name = layer_config.get('name', 'unnamed')
            print(f"    • {layer_name}: {layer_class}")
    
    # Display labels
    if models['labels']:
        print("\n✓ Emotion Labels:")
        for emotion, idx in sorted(models['labels'].items(), key=lambda x: x[1]):
            print(f"  - {emotion}: {idx}")
    
    # Display scaler info
    if models['scaler']:
        print("\n✓ Feature Scaler:")
        print(f"  - Number of features: {len(models['scaler'].mean_)}")
        print(f"  - Mean (first 5): {models['scaler'].mean_[:5]}")
        print(f"  - Scale (first 5): {models['scaler'].scale_[:5]}")
    
    print("\n" + "=" * 60)
    print("IMPORTANT: Use ModelLoader class to load models in code!")
    print("=" * 60)
    print("\nUsage Example:")
    print("  from model_loader import ModelLoader")
    print("  model = ModelLoader.load_emotion_model()")
    print("  labels = ModelLoader.load_labels()")
    print("  scaler = ModelLoader.load_scaler()")
