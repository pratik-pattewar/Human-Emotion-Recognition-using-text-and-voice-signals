# Quick Start Guide - Audio & Facial Emotion Detection

## 🚀 Quick Start (5 minutes)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Organize Your Datasets

**Facial Emotion Data (Already copied):**
- Images are in `train/` and `test/` folders organized by emotion

**Audio Emotion Data (Optional):**

**Choose ONE option:**

#### Option A: Auto-Download RAVDESS (Recommended)
```bash
python download_audio_dataset.py
# Select option 1, wait for download/extraction
```

#### Option B: Quick Download TESS (Smaller)
1. Download: https://tspace.library.utoronto.ca/handle/1807/24602
2. Extract to `data/audio/train/`
3. Organize by emotion folders

#### Option C: Use Your Own Audio
- Create folders: `data/audio/train/{angry,disgust,fear,happy,neutral,sad,surprised}/`
- Add .wav or .mp3 files to each folder

### 3. Train Audio Model (Optional)
```bash
python train_audio_model.py
```
- Takes 30min-2hrs depending on dataset size
- Creates: `models/audio_emotion_model.h5`

### 4. Train Facial Model
```bash
python train.py
```
- Uses images in `train/` folder
- Creates: `emotion_model.h5`

### 5. Run the Application
```bash
python app.py
```
- Opens web interface
- Access at: `http://localhost:5000`

## 📁 Project Structure

```
project/
├── train/                          # Facial emotion images
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprised/
│
├── test/                           # Test facial images
│   └── (same emotion structure)
│
├── data/audio/
│   ├── train/                      # Audio emotion files
│   │   ├── angry/
│   │   ├── disgust/
│   │   ├── fear/
│   │   ├── happy/
│   │   ├── neutral/
│   │   ├── sad/
│   │   └── surprised/
│   └── test/
│
├── models/
│   ├── emotion_model.h5            # Facial emotion model
│   ├── audio_emotion_model.h5      # Audio emotion model (if trained)
│   ├── audio_scaler.pkl            # Audio feature scaler
│   └── audio_labels.pkl            # Audio emotion labels
│
├── app.py                          # Web application
├── train.py                        # Train facial model
├── train_audio_model.py            # Train audio model
├── audio_features.py               # Audio feature extraction
├── download_audio_dataset.py       # Download datasets
└── requirements.txt                # Dependencies
```

## 🎯 Features

### Facial Emotion Detection
- Real-time facial emotion detection from webcam
- Upload image files for analysis
- 7 emotions: angry, disgust, fear, happy, neutral, sad, surprised
- CNN-based model trained on facial images

### Audio Emotion Detection
- Real-time voice emotion detection
- Upload audio files (MP3, WAV) for analysis
- 7 emotions with high accuracy
- MFCC + spectral features
- CNN-based model trained on speech data

### Text Emotion Detection
- Convert speech to text using speech recognition
- Analyze text sentiment
- Integrated with transformers library

## ⚙️ Configuration

### Audio Dataset Options

| Dataset | Size | Speakers | License | Link |
|---------|------|----------|---------|------|
| RAVDESS | 26 GB | 24 | CC-BY-NC-SA | https://zenodo.org/record/1188976 |
| TESS | 3.2 GB | 2 | Free | https://tspace.library.utoronto.ca/handle/1807/24602 |
| EMODB | 350 MB | 10 | Academic | http://www.expressive-speech.net/ |

### Modify Training Parameters

Edit `train_audio_model.py`:
```python
# Line 130-140
history = model.train(
    X, y,
    epochs=50,          # Increase for better accuracy
    batch_size=32,      # Reduce if out of memory
    validation_split=0.2
)
```

## 🔧 Troubleshooting

### Problem: "No audio files found"
```
✓ Solution: Check data/audio/train/ has emotion folders with .wav/.mp3 files
```

### Problem: "Out of memory during training"
```
✓ Solution: 
  - Reduce epochs: 50 → 20
  - Reduce batch_size: 32 → 16
  - Use smaller dataset (TESS instead of RAVDESS)
```

### Problem: "Audio library errors"
```
✓ Solution:
  pip install --upgrade librosa
  pip install --upgrade pydub
```

### Problem: "Python not found"
```
✓ Solution: Use full path or activate virtual environment first
```

## 📊 Expected Performance

### With RAVDESS Dataset
- Audio Emotion Accuracy: 80-85%
- Training Time: 2-4 hours (GPU) / 8-12 hours (CPU)

### With TESS Dataset
- Audio Emotion Accuracy: 75-80%
- Training Time: 30 minutes (CPU)

### Facial Emotion
- Accuracy: 70-80% on test set
- Real-time inference: 30+ FPS on modern GPU

## 🌐 Web Interface

Once running at `http://localhost:5000`:

1. **Video Input**: Real-time webcam emotion detection
2. **Image Upload**: Upload photo for analysis
3. **Audio Upload**: Upload audio file for emotion recognition
4. **Voice Input**: Record audio from microphone
5. **Text Input**: Type or paste text for sentiment analysis

## 📚 Detailed Documentation

For more information, see:
- `AUDIO_SETUP.md` - Audio dataset setup guide
- `README.md` - Full project documentation
- `requirements.txt` - All dependencies and versions

## 💡 Tips

1. **Start with facial detection** - don't need audio dataset initially
2. **Use TESS for testing** - smaller, faster to download
3. **Pre-process audio** - Convert all to 16kHz, mono WAV for consistency
4. **Monitor training** - Watch for overfitting (val_loss increases)
5. **Data augmentation** - For audio: pitch shifting, time stretching, noise

## 🎓 Learning Resources

- **Audio Processing**: https://librosa.org/doc/latest/index.html
- **Speech Emotion**: https://github.com/topics/speech-emotion-recognition
- **TensorFlow Tutorials**: https://www.tensorflow.org/tutorials
- **OpenCV for Vision**: https://docs.opencv.org/

## 📞 Support

For issues or questions:
1. Check troubleshooting section above
2. Review `AUDIO_SETUP.md` for audio-specific issues
3. Check GitHub issues/discussions
4. Ensure all dependencies are installed: `pip list`

---

**Ready to go!** 🚀 Follow the 5-step quick start above to get emotion detection working in minutes.
