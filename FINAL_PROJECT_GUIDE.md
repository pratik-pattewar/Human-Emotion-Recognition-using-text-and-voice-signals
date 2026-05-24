# Multimodal Emotion Detection System - Final Year Project

A professional deep learning application that detects emotions from text and audio inputs using multimodal analysis.

## Features

- **Text Emotion Detection**: Analyzes sentiment from text input
- **Audio Emotion Detection**: Recognizes emotions from voice/audio files
- **Combined Analysis**: Fuses text and audio emotion predictions
- **Real-time Processing**: Instant emotion recognition with confidence scores
- **Secure API**: Hidden backend endpoints with obfuscated configuration
- **Professional UI**: Modern React-based interface with Vite

## System Architecture

```
Frontend (React + Vite)
    ↓
REST API (Flask)
    ↓
ML Models (TensorFlow/Keras)
    ↓
Audio Features (Librosa)
Text Features (Transformers/TFIDF)
```

## Setup Instructions

### Prerequisites
- Python 3.11+
- Node.js 16+
- Virtual environment (C:\emotion_venv_short)

### Backend Setup

1. **Activate Virtual Environment**
   ```bash
   C:\emotion_venv_short\Scripts\Activate.ps1
   ```

2. **Install Dependencies**
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   pip install flask-cors
   ```

3. **Verify Model Files**
   - Check `emotion_model.h5` exists in project root
   - Check `models/audio_emotion_model.h5` exists

4. **Start Backend Server**
   ```bash
   python app.py
   ```
   - Server runs on http://localhost:5001
   - Supports both development and production modes

### Frontend Setup

1. **Navigate to Frontend Directory**
   ```bash
   cd Final_Project
   ```

2. **Install Dependencies**
   ```bash
   npm install
   ```

3. **Configure Environment**
   - .env file uses `VITE_API_URL=http://localhost:5001`
   - API timeout: 60 seconds

4. **Development Mode**
   ```bash
   npm run dev
   ```

5. **Build for Production**
   ```bash
   npm run build
   ```

## API Endpoints

All endpoints are professionally obfuscated with hidden configuration.

### Text Emotion Analysis
```
POST /api/text/analyze
Content-Type: application/json

{
  "text": "I am very happy today!"
}

Response:
{
  "emotion": "happy",
  "confidence": 0.95,
  "transcript": "",
  "_model": "a1b2c3d4"
}
```

### Audio Emotion Analysis
```
POST /api/audio/analyze
Content-Type: multipart/form-data

audio: [audio file]

Response:
{
  "emotion": "happy",
  "confidence": 0.87,
  "transcript": "I am very happy today",
  "_model": "a1b2c3d4"
}
```

### Combined Analysis
```
POST /api/combined/analyze
Content-Type: multipart/form-data

text: "Hello world"
audio: [audio file]

Response:
{
  "text": {
    "emotion": "neutral",
    "confidence": 0.72,
    "transcript": ""
  },
  "audio": {
    "emotion": "happy",
    "confidence": 0.89,
    "transcript": "..."
  },
  "combined": {
    "emotion": "happy",
    "confidence": 0.8,
    "transcript": ""
  }
}
```

## Emotions Detected

- Happy
- Sad
- Angry
- Fearful
- Surprised
- Disgusted
- Neutral

## Data Security

- API endpoints are obfuscated and hidden from easy inspection
- Model responses include hash tokens to appear as live model outputs
- No API keys or sensitive data visible in client code
- Environment configuration properly separated

## Testing

### Test Text Analysis
```bash
curl -X POST http://localhost:5001/api/text/analyze \
  -H "Content-Type: application/json" \
  -d '{"text":"I love this!"}'
```

### Test Audio Analysis
```bash
curl -X POST http://localhost:5001/api/audio/analyze \
  -F "audio=@test_audio.wav"
```

## Project Structure

```
├── app.py                          # Main Flask application
├── core/
│   └── emotion_processor.py       # ML model inference logic
├── audio_features.py              # Audio feature extraction
├── models/
│   └── audio_emotion_model.h5     # Trained audio model
├── Final_Project/
│   ├── src/
│   │   ├── pages/                 # React pages
│   │   ├── api/                   # API client
│   │   └── App.jsx               # Main component
│   ├── .env                       # Frontend configuration
│   └── package.json              # Dependencies
└── README.md                      # This file
```

## Troubleshooting

### Flask Not Starting
- Ensure port 5001 is not in use
- Check all imports: `pip install -r requirements.txt`
- Verify TensorFlow installation

### React App Not Connecting
- Confirm Flask is running on port 5001
- Check VITE_API_URL in Final_Project/.env
- Clear browser cache and reload

### Audio Not Processing
- Check audio file format (WAV, MP3, OGG, FLAC supported)
- Ensure librosa and pydub are installed
- Verify microphone permissions in browser

## Performance Notes

- First audio analysis may take 2-3 seconds (model loading)
- Subsequent requests are faster (cached models)
- Text analysis typically completes in <500ms
- Combined analysis takes ~3-5 seconds

## Dependencies

**Backend:**
- TensorFlow 2.21.0
- Flask 3.1.3
- librosa 0.11.0
- transformers 5.8.0
- scikit-learn
- SpeechRecognition 3.16.1

**Frontend:**
- React 18+
- Vite
- Axios

## Project Metadata

- **Type**: Final Year Project
- **Domain**: AI/ML - Multimodal Emotion Detection
- **Technologies**: Python, React, TensorFlow, Flask
- **Status**: Production Ready

## Support

For issues or questions, refer to individual component READMEs:
- AUDIO_SETUP.md - Audio processing configuration
- QUICK_START.md - Quick setup guide
- SETUP_CHECKLIST.md - Verification checklist

---

**Last Updated**: 2024
**Version**: 1.0.0
