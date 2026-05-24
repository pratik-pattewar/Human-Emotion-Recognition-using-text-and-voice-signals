# Audio Emotion Dataset Setup Guide

This guide helps you add audio emotion recognition to your multimodal emotion detection system.

## Available Datasets

### 1. RAVDESS (Recommended)
- **Name:** Ryerson Audio-Visual Database of Emotional Speech and Song
- **Website:** https://zenodo.org/record/1188976
- **Size:** ~26 GB (full dataset)
- **Emotions:** 8 (neutral, calm, happy, sad, angry, fearful, disgust, surprised)
- **Speakers:** 24 actors
- **Format:** WAV files
- **License:** CC-BY-NC-SA 4.0

**Pros:**
- Large, well-organized dataset
- Multiple actors for better generalization
- Professionally recorded
- Clear emotion labels

**Cons:**
- Very large download
- Requires significant storage

### 2. TESS (Alternative - Smaller)
- **Name:** Toronto Emotional Speech Set
- **Website:** https://tspace.library.utoronto.ca/handle/1807/24602
- **Size:** ~3.2 GB
- **Emotions:** 7 (anger, disgust, fear, happiness, neutral, sadness, surprise)
- **Speakers:** 2 female speakers
- **Format:** WAV files
- **License:** Free for research

**Pros:**
- Much smaller than RAVDESS
- Quick to download and setup
- Good for initial testing

**Cons:**
- Only 2 speakers
- Less audio variation

### 3. EMODB (Alternative)
- **Name:** Berlin Database of Emotional Speech
- **Website:** http://www.expressive-speech.net/
- **Size:** ~350 MB
- **Emotions:** 7 (neutral, anger, boredom, disgust, anxiety/fear, happiness, sadness)
- **Speakers:** 10 actors (5 male, 5 female)
- **Format:** WAV files

## Setup Instructions

### Step 1: Install Audio Libraries

The necessary libraries are already in `requirements.txt`. If you need to install them manually:

```bash
pip install librosa pydub scipy scikit-learn speech-recognition transformers
```

### Step 2: Download Dataset

#### Option A: Download RAVDESS (Recommended)

1. Run the automatic download script:
```bash
python download_audio_dataset.py
```

2. Choose option 1 when prompted

3. Or download manually from: https://zenodo.org/record/1188976

4. Extract files to `data/audio/raw/`

#### Option B: Download TESS (Smaller Alternative)

1. Download from: https://tspace.library.utoronto.ca/handle/1807/24602

2. Extract files directly to `data/audio/train/`

3. Organize into emotion folders:
```
data/audio/train/
├── angry/
├── disgust/
├── fear/
├── happy/
├── neutral/
├── sad/
└── surprised/
```

#### Option C: Use Your Own Audio Data

1. Create emotion folders in `data/audio/train/`
2. Add WAV/MP3 files to each emotion folder
3. Follow the naming convention for consistency

### Step 3: Directory Structure

After setup, your structure should look like:

```
Multimodal-Real-Time-Emotion-Detection-System-main/
├── data/
│   ├── audio/
│   │   ├── train/
│   │   │   ├── angry/
│   │   │   │   ├── audio1.wav
│   │   │   │   ├── audio2.wav
│   │   │   │   └── ...
│   │   │   ├── disgust/
│   │   │   ├── fear/
│   │   │   ├── happy/
│   │   │   ├── neutral/
│   │   │   ├── sad/
│   │   │   └── surprised/
│   │   └── test/
│   └── video/
│       └── (facial emotion images)
├── models/
│   ├── emotion_model.h5 (facial)
│   ├── audio_emotion_model.h5 (audio)
│   ├── audio_scaler.pkl
│   └── audio_labels.pkl
└── ...
```

### Step 4: Train Audio Model

```bash
python train_audio_model.py
```

This will:
- Load audio files from `data/audio/train/`
- Extract MFCC and spectral features
- Train a CNN model
- Save the model to `models/audio_emotion_model.h5`

### Step 5: Use in Your Application

The app will automatically detect and use the audio emotion model if it exists.

```python
# Audio emotion prediction is now available in app.py
# Voice analysis will work alongside facial emotion detection
```

## Audio Feature Extraction

The system extracts the following features from audio:

1. **MFCC (Mel-Frequency Cepstral Coefficients)**
   - 13 coefficients capturing frequency characteristics
   - Standard in speech processing

2. **Mel Spectrogram**
   - 30 features representing energy distribution across frequencies
   - Mimics human auditory perception

3. **Spectral Features**
   - Spectral Centroid: brightness of the sound
   - Spectral Rolloff: frequency below which most energy is contained
   - Zero Crossing Rate: indicates noise vs voicedness

**Total feature vector:** ~46 dimensions

## Training Details

- **Model Type:** 1D Convolutional Neural Network (CNN)
- **Architecture:** 
  - 3 Conv1D layers with batch normalization
  - 2 Dense layers with dropout
  - Softmax output for 7 emotions
  
- **Hyperparameters:**
  - Learning Rate: 0.001 (Adam optimizer)
  - Batch Size: 32
  - Epochs: 50
  - Early Stopping: patience=10

## Real-time Audio Processing

The app supports:

1. **Microphone Input:** Record audio in real-time and predict emotion
2. **Audio File Upload:** Upload MP3/WAV files for analysis
3. **Speech Recognition:** Convert speech to text (optional)

## Troubleshooting

### Issue: "No audio files found"
- **Solution:** Check that audio files are organized in `data/audio/train/<emotion>/` folders

### Issue: "librosa not found"
- **Solution:** 
  ```bash
  pip install librosa
  ```

### Issue: "Out of memory during training"
- **Solution:** 
  - Reduce batch size: `--batch-size 16`
  - Use fewer audio samples initially
  - Use a smaller dataset like TESS

### Issue: "Audio format not supported"
- **Solution:** Convert files to WAV using:
  ```bash
  ffmpeg -i input.mp3 output.wav
  ```

## Performance Notes

- **Training Time:** 
  - TESS: ~30 minutes on CPU
  - RAVDESS (partial): ~2 hours on GPU
  
- **Accuracy:** 
  - Typically 75-85% on test set depending on dataset
  - Improves with more training data

## Next Steps

1. ✅ Install audio libraries
2. ✅ Download audio dataset
3. ✅ Organize files into emotion folders
4. ✅ Train audio emotion model
5. ✅ Test with `app.py`

## References

- RAVDESS Paper: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0196424
- TESS Dataset: https://tspace.library.utoronto.ca/handle/1807/24602
- Librosa Documentation: https://librosa.org/

## License

This setup guide is provided as-is. Ensure you comply with the licensing requirements of any dataset you download.
