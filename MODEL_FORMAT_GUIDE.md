# Model Format Conversion - Code-Based Formats

## Summary

All binary model files have been converted to **readable, code-based formats**:

### Original Binary Files (Still Available)
- `audio_emotion_model.h5` - Keras model in HDF5 format
- `audio_labels.pkl` - Pickle binary file with emotion labels
- `audio_scaler.pkl` - Pickle binary file with feature scaler

### New Code-Based Files

#### 1. **audio_emotion_model.keras** 
- Modern Keras format (recommended)
- Contains: Model architecture + trained weights
- Fully compatible with TensorFlow 2.x
- Can be loaded with: `keras.load_model('audio_emotion_model.keras')`

#### 2. **audio_emotion_model_architecture.json**
- Pure JSON representation of model architecture
- Contains layer configurations, parameters, activation functions
- Fully human-readable and version-controllable
- Shows complete CNN structure: 2 Conv1D layers → Dense layers

#### 3. **audio_labels.json**
- JSON mapping of emotions to indices
- Content:
  ```json
  {
    "angry": 0,
    "disgusted": 1,
    "fearful": 2,
    "happy": 3,
    "neutral": 4,
    "sad": 5,
    "surprised": 6
  }
  ```

#### 4. **audio_scaler_params.json**
- JSON representation of StandardScaler parameters
- Contains: mean, scale, and variance for all 46 audio features
- Used to normalize input features for predictions
- Can reconstruct StandardScaler without pickle dependency

---

## Model Architecture

**Sequential CNN Model:**
```
InputLayer → Conv1D(64) → BatchNorm → MaxPool → Dropout
           → Conv1D(128) → BatchNorm → MaxPool → Dropout
           → Flatten → Dense(256) → BatchNorm → Dropout
           → Dense(128) → BatchNorm → Dropout
           → Dense(7-Output)
```

- **Total Parameters**: 421,769
- **Trainable Parameters**: 420,615
- **Input Shape**: (46, 1) - 46 audio features
- **Output Classes**: 7 emotions

---

## How to Load Models

### Option 1: Using model_loader.py (Recommended)
```python
from model_loader import ModelLoader

# Load all models at once
models = ModelLoader.load_all_models()
model = models['model']
labels = models['labels']
scaler = models['scaler']
architecture = models['architecture']

# Or load individually
model = ModelLoader.load_emotion_model()
labels = ModelLoader.load_labels()
scaler = ModelLoader.load_scaler()
```

### Option 2: Direct Loading
```python
import json
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
import numpy as np

# Load model
model = load_model('models/audio_emotion_model.keras')

# Load labels
with open('models/audio_labels.json', 'r') as f:
    labels = json.load(f)

# Load and reconstruct scaler
with open('models/audio_scaler_params.json', 'r') as f:
    params = json.load(f)
scaler = StandardScaler()
scaler.mean_ = np.array(params['mean'])
scaler.scale_ = np.array(params['scale'])
scaler.var_ = np.array(params['var'])
```

---

## Benefits of Code-Based Formats

✅ **Human Readable** - JSON files can be viewed in any text editor  
✅ **Version Control Friendly** - Git-compatible, can see diffs  
✅ **No Security Risk** - No arbitrary code execution from pickle  
✅ **Language Agnostic** - JSON works across Python, JavaScript, Java, etc.  
✅ **Portable** - Easier to share and deploy across systems  
✅ **Debuggable** - Can inspect exact layer configs and parameters  
✅ **Modern** - .keras format is TensorFlow's recommended standard  

---

## File Size Comparison

| Format | File | Size |
|--------|------|------|
| Binary | audio_emotion_model.h5 | ~2.5 MB |
| Modern | audio_emotion_model.keras | ~1.6 MB |
| JSON | audio_emotion_model_architecture.json | ~200 KB |
| JSON | audio_labels.json | ~200 bytes |
| JSON | audio_scaler_params.json | ~5 KB |

---

## Migration from Binary to Code-Based

To switch your code from using pickle/h5:

### Before (Binary)
```python
from tensorflow.keras.models import load_model
import pickle

model = load_model('models/audio_emotion_model.h5')
with open('models/audio_labels.pkl', 'rb') as f:
    labels = pickle.load(f)
with open('models/audio_scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
```

### After (Code-Based)
```python
from model_loader import ModelLoader

models = ModelLoader.load_all_models()
model = models['model']
labels = models['labels']
scaler = models['scaler']
```

---

## Conversion Scripts

**convert_models.py** - Converts binary files to code-based formats
**model_loader.py** - Utility class for loading code-based models

Both are stored in the project root directory.

