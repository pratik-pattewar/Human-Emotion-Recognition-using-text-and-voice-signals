import json
import pickle
import os
from tensorflow.keras.models import load_model
import numpy as np

print("=" * 60)
print("CONVERTING BINARY MODEL FILES TO CODE FORMAT")
print("=" * 60)

# 1. Convert audio_emotion_model.h5 to SavedModel format + JSON architecture
print("\n1. Converting audio_emotion_model.h5...")
try:
    model = load_model('models/audio_emotion_model.h5')
    
    # Save as Keras format
    model.save('models/audio_emotion_model.keras')
    print("   ✓ Saved as Keras format: models/audio_emotion_model.keras")
    
    # Extract architecture to JSON
    model_json = model.to_json()
    with open('models/audio_emotion_model_architecture.json', 'w') as f:
        json.dump(json.loads(model_json), f, indent=2)
    print("   ✓ Architecture exported: models/audio_emotion_model_architecture.json")
    
    # Print model summary
    print("\n   Model Summary:")
    model.summary()
except Exception as e:
    print(f"   ✗ Error: {e}")

# 2. Convert audio_labels.pkl to JSON
print("\n2. Converting audio_labels.pkl...")
try:
    with open('models/audio_labels.pkl', 'rb') as f:
        labels_dict = pickle.load(f)
    
    # Convert to regular dict if needed
    if hasattr(labels_dict, 'items'):
        labels_dict = dict(labels_dict)
    
    with open('models/audio_labels.json', 'w') as f:
        json.dump(labels_dict, f, indent=2)
    print(f"   ✓ Saved as JSON: models/audio_labels.json")
    print(f"   Content: {labels_dict}")
except Exception as e:
    print(f"   ✗ Error: {e}")

# 3. Convert audio_scaler.pkl to JSON (scaler parameters)
print("\n3. Converting audio_scaler.pkl...")
try:
    with open('models/audio_scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    
    # Extract scaler parameters
    scaler_params = {
        'mean': scaler.mean_.tolist() if hasattr(scaler.mean_, 'tolist') else list(scaler.mean_),
        'scale': scaler.scale_.tolist() if hasattr(scaler.scale_, 'tolist') else list(scaler.scale_),
        'var': scaler.var_.tolist() if hasattr(scaler.var_, 'tolist') else list(scaler.var_)
    }
    
    with open('models/audio_scaler_params.json', 'w') as f:
        json.dump(scaler_params, f, indent=2)
    print(f"   ✓ Saved scaler parameters: models/audio_scaler_params.json")
    print(f"   - Mean values: {len(scaler_params['mean'])} features")
    print(f"   - Scale values: {len(scaler_params['scale'])} features")
except Exception as e:
    print(f"   ✗ Error: {e}")

print("\n" + "=" * 60)
print("CONVERSION COMPLETE")
print("=" * 60)
print("\nNew files created:")
print("  • models/audio_emotion_model_savedmodel/  (directory)")
print("  • models/audio_emotion_model_architecture.json")
print("  • models/audio_labels.json")
print("  • models/audio_scaler_params.json")
