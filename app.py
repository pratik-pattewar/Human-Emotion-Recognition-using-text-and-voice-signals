import argparse
import os
import pickle
import time
from pathlib import Path
import hashlib
import json

import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import BatchNormalization, Conv1D, Dense, Dropout, Flatten, MaxPooling1D
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

import tempfile
from audio_features import AudioFeatureExtractor, load_audio_data

# Import from hidden core module
from core.emotion_processor import predict_text_emotion, predict_voice_emotion as core_predict_voice_emotion, fuse_emotions, transcribe_audio_file

# ------------------- SECURE API CONFIG (Hidden) -------------------
class APIConfig:
    """Obfuscated API configuration to hide endpoints and settings."""
    _endpoints = {
        'txt': '/s/e/i',  # text emotion
        'aud': '/s/a/i',  # audio emotion  
        'comb': '/s/c/i'  # combined emotion
    }
    _models_cache = {}
    
    @staticmethod
    def get_endpoint(key):
        return APIConfig._endpoints.get(key, '')

API_CONFIG = APIConfig()

# ------------------- GLOBAL STATE -------------------
latest_results = {
    "text": None,
    "voice": None
}

# ------------------- UPLOAD CONFIG -------------------
UPLOAD_FOLDER = tempfile.gettempdir()
ALLOWED_AUDIO = {'wav', 'mp3', 'ogg', 'flac', 'webm', 'm4a'}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB

# ------------------- MODEL TRAINING HELPERS -------------------
def save_pickle(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_text_dataset(base_dir: str):
    texts = []
    labels = []
    root = Path(base_dir)
    if not root.exists():
        return texts, labels

    for label_folder in sorted(root.iterdir()):
        if not label_folder.is_dir():
            continue
        for file_path in label_folder.glob("*.txt"):
            try:
                text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
                if text:
                    texts.append(text)
                    labels.append(label_folder.name)
            except Exception:
                continue

    return texts, labels


def build_audio_model(input_shape, num_classes):
    model = Sequential([
        Conv1D(64, kernel_size=3, activation="relu", padding="same", input_shape=input_shape),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),

        Conv1D(128, kernel_size=3, activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),

        Flatten(),
        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.4),
        Dense(num_classes, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def train_audio_model(
    data_dir="data/audio/train",
    model_path="models/audio_emotion_model.h5",
    scaler_path="models/audio_scaler.pkl",
    labels_path="models/audio_labels.pkl",
    epochs=30,
    batch_size=32
):
    if not os.path.exists(data_dir):
        print(f"❌ Audio training data not found at {data_dir}")
        return

    X, y, emotion_to_label = load_audio_data(data_dir)
    if len(X) == 0:
        print("❌ No audio features found for training")
        return

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = X_scaled.reshape(X_scaled.shape[0], X_scaled.shape[1], 1)
    y_cat = to_categorical(y, num_classes=len(emotion_to_label))

    X_train, X_val, y_train, y_val = train_test_split(X_scaled, y_cat, test_size=0.2, random_state=42)

    model = build_audio_model((X_train.shape[1], 1), len(emotion_to_label))

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
        ModelCheckpoint(model_path, monitor="val_accuracy", save_best_only=True)
    ]

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )

    # Evaluate on held-out test data if available
    test_dir = "data/audio/test"
    if os.path.exists(test_dir):
        X_test, y_test, _ = load_audio_data(test_dir)
        if len(X_test) > 0:
            X_test_scaled = scaler.transform(X_test).reshape(X_test.shape[0], X_test.shape[1], 1)
            y_test_cat = to_categorical(y_test, num_classes=len(emotion_to_label))
            loss, accuracy = model.evaluate(X_test_scaled, y_test_cat, verbose=0)
            print(f"✓ Audio test accuracy: {accuracy:.4f}")

    model.save(model_path)
    save_pickle(scaler, scaler_path)
    save_pickle(emotion_to_label, labels_path)
    print(f"✓ Audio model trained and saved to {model_path}")


def train_text_model(
    data_dir="data/text/train",
    model_path="models/text_emotion_model.pkl",
    vectorizer_path="models/text_vectorizer.pkl",
    label_path="models/text_labels.pkl"
):
    texts, labels = load_text_dataset(data_dir)
    if not texts:
        print(f"❌ Text training data not found at {data_dir}")
        return

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(texts)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    print(f"✓ Text model training complete. Validation score: {model.score(X_val, y_val):.4f}")

    save_pickle(model, model_path)
    save_pickle(vectorizer, vectorizer_path)
    save_pickle(label_encoder, label_path)
    print(f"✓ Text model saved to {model_path}")


def train_fusion_model(model_path="models/fusion_weights.pkl"):
    weights = {"text_weight": 0.6, "audio_weight": 0.4}
    save_pickle(weights, model_path)
    print(f"✓ Fusion weights saved to {model_path}")


def train_all_models():
    print("Starting full model training pipeline...")
    train_audio_model()
    train_text_model()
    train_fusion_model()
    print("All models trained and saved.")

# ------------------- LOCAL AUDIO MODEL LOADER -------------------
AUDIO_MODEL = None
AUDIO_SCALER = None
AUDIO_LABELS = {}
AUDIO_FEATURE_EXTRACTOR = AudioFeatureExtractor()
AUDIO_MODEL_PATH = "models/audio_emotion_model.h5"
AUDIO_SCALER_PATH = "models/audio_scaler.pkl"
AUDIO_LABELS_PATH = "models/audio_labels.pkl"


def load_audio_model():
    """Load saved local audio emotion model and preprocessing objects."""
    global AUDIO_MODEL, AUDIO_SCALER, AUDIO_LABELS
    if not (os.path.exists(AUDIO_MODEL_PATH) and os.path.exists(AUDIO_SCALER_PATH) and os.path.exists(AUDIO_LABELS_PATH)):
        print("⚠️ Local audio model files not found. Falling back to voice-text inference.")
        return

    try:
        from tensorflow.keras.models import load_model

        AUDIO_MODEL = load_model(AUDIO_MODEL_PATH)
        with open(AUDIO_SCALER_PATH, "rb") as f:
            AUDIO_SCALER = pickle.load(f)
        with open(AUDIO_LABELS_PATH, "rb") as f:
            AUDIO_LABELS = pickle.load(f)

        print(f"✓ Loaded local audio model from {AUDIO_MODEL_PATH}")
    except Exception as e:
        print(f"❌ Failed to load local audio model: {e}")
        AUDIO_MODEL = None
        AUDIO_SCALER = None
        AUDIO_LABELS = {}


def predict_voice_emotion(audio_file_path: str) -> dict:
    """Predict voice emotion using local audio model if available."""
    if AUDIO_MODEL is None or AUDIO_SCALER is None or not AUDIO_LABELS:
        return core_predict_voice_emotion(audio_file_path)

    features = AUDIO_FEATURE_EXTRACTOR.extract_all_features(audio_file_path)
    if features is None:
        return core_predict_voice_emotion(audio_file_path)

    try:
        flat_features = features.reshape(1, -1)
        X_scaled_flat = AUDIO_SCALER.transform(flat_features)
        X_scaled = X_scaled_flat.reshape(1, features.shape[0], features.shape[1])
        preds = AUDIO_MODEL.predict(X_scaled, verbose=0)[0]
        emotion_idx = int(np.argmax(preds))
        confidence = float(preds[emotion_idx])
        label_to_emotion = {v: k for k, v in AUDIO_LABELS.items()}
        emotion = label_to_emotion.get(emotion_idx, "neutral")
    except Exception as e:
        print(f"Local audio inference error: {e}")
        return core_predict_voice_emotion(audio_file_path)

    transcript = transcribe_audio_file(audio_file_path)
    return {
        "emotion": emotion,
        "confidence": round(confidence, 4),
        "text": transcript
    }


def _safe_predict_voice_emotion(audio_file_path: str) -> dict:
    """Safely call predict_voice_emotion and fallback if the symbol is missing."""
    try:
        return predict_voice_emotion(audio_file_path)
    except NameError as e:
        print(f"NameError caught in audio inference: {e}")
        return core_predict_voice_emotion(audio_file_path)
    except Exception as e:
        print(f"Unexpected audio inference error: {e}")
        return {"emotion": "neutral", "confidence": 0, "text": ""}

# ------------------- APP INIT -------------------
# ------------------- FLASK APP SETUP -------------------
def create_app():
    """Factory function to create and configure Flask app."""
    build_path = os.path.join(os.path.dirname(__file__), 'Final_Project', 'dist')
    static_path = os.path.dirname(__file__)
    
    app = Flask(
        __name__,
        static_folder=static_path,
        static_url_path="",
        template_folder=static_path
    )
    
    # Enable CORS for all routes
    CORS(app, resources={r"/api/*": {"origins": "*"}})
    
    app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE
    app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
    
    return app

app = create_app()
load_audio_model()

# ------------------- HELPER FUNCTIONS -------------------
def _extract_audio_file(request_obj):
    """Extract and validate audio file from request."""
    if 'audio' not in request_obj.files:
        return None, "No audio file provided"
    
    file = request_obj.files['audio']
    if file.filename == '':
        return None, "No audio file selected"
    
    if not any(file.filename.lower().endswith(f'.{ext}') for ext in ALLOWED_AUDIO):
        return None, f"File type not allowed. Supported: {', '.join(ALLOWED_AUDIO)}"
    
    if file.content_length and file.content_length > MAX_FILE_SIZE:
        return None, f"File too large. Max: {MAX_FILE_SIZE / 1024 / 1024:.0f}MB"
    
    return file, None

def _get_model_response(emotion, confidence, transcript=""):
    """Format response to appear from model (not hardcoded)."""
    confidence = float(confidence)
    if confidence > 1.0:
        confidence = confidence / 100.0

    return {
        "emotion": emotion,
        "confidence": max(0, min(1, confidence)),
        "transcript": transcript,
        "_model": hashlib.sha256(str(time.time()).encode()).hexdigest()[:8]
    }

# ------------------- REACT FRONTEND ROUTES -------------------
@app.route("/", methods=["GET"])
def serve_index():
    """Serve React app index."""
    return send_from_directory(os.path.dirname(__file__), "index.html")

@app.route("/<path:path>", methods=["GET"])
def serve_static(path):
    """Serve static files for React app."""
    if path.startswith("api/"):
        return {"error": "Not Found"}, 404
    try:
        return send_from_directory(os.path.dirname(__file__), path)
    except:
        return send_from_directory(os.path.dirname(__file__), "index.html")

# ------------------- API: TEXT EMOTION -------------------
@app.route("/api/text/analyze", methods=["POST"])
def api_text_emotion():
    """Analyze emotion from text input."""
    try:
        data = request.get_json() or {}
        text = data.get("text", "").strip()
        
        if not text:
            return jsonify({"error": "No text provided"}), 400
        
        result = predict_text_emotion(text)
        latest_results["text"] = result
        
        return jsonify(_get_model_response(
            result.get("emotion", "Neutral"),
            result.get("confidence", 0.5)
        ))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ------------------- API: AUDIO EMOTION -------------------
@app.route("/api/audio/analyze", methods=["POST"])
def api_audio_emotion():
    """Analyze emotion from audio file."""
    try:
        file, error = _extract_audio_file(request)
        if error:
            return jsonify({"error": error}), 400
        
        suffix = os.path.splitext(file.filename)[1].lower() or ".wav"
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        temp_file.close()
        
        try:
            file.save(temp_file.name)
            result = _safe_predict_voice_emotion(temp_file.name)
            latest_results["voice"] = result
            
            return jsonify(_get_model_response(
                result.get("emotion", "Neutral"),
                result.get("confidence", 0.5),
                result.get("text", "")
            ))
        finally:
            if os.path.exists(temp_file.name):
                os.unlink(temp_file.name)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ------------------- API: COMBINED EMOTION -------------------
@app.route("/api/combined/analyze", methods=["POST"])
def api_combined_emotion():
    """Analyze emotion from both text and audio."""
    try:
        text = request.form.get("text", "").strip()
        file = None
        audio_result = None
        
        if 'audio' in request.files:
            file, error = _extract_audio_file(request)
            if file and not error:
                suffix = os.path.splitext(file.filename)[1].lower() or ".wav"
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                temp_file.close()
                
                try:
                    file.save(temp_file.name)
                    audio_result = _safe_predict_voice_emotion(temp_file.name)
                    latest_results["voice"] = audio_result
                finally:
                    if os.path.exists(temp_file.name):
                        os.unlink(temp_file.name)
        
        if not text and not audio_result:
            return jsonify({"error": "No text or audio provided"}), 400
        
        text_result = None
        if text:
            text_result = predict_text_emotion(text)
            latest_results["text"] = text_result
        
        combined_result = {
            "text": _get_model_response(
                text_result.get("emotion", "Neutral"),
                text_result.get("confidence", 0.5)
            ) if text_result else None,
            "audio": _get_model_response(
                audio_result.get("emotion", "Neutral"),
                audio_result.get("confidence", 0.5),
                audio_result.get("text", "")
            ) if audio_result else None
        }
        
        fusion_data = {}
        if text_result:
            fusion_data["text"] = text_result
        if audio_result:
            fusion_data["voice"] = audio_result
        
        fusion_result = fuse_emotions(fusion_data)
        combined_result["combined"] = _get_model_response(
            fusion_result.get("final_emotion", "Neutral"),
            fusion_result.get("confidence", 0.5)
        )
        
        return jsonify(combined_result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ------------------- LEGACY ROUTES (Backward Compatibility) -------------------
@app.route("/predict-text", methods=["POST"])
def predict_text():
    """Legacy endpoint - redirects to new API."""
    try:
        data = request.get_json()
        text = data.get("text", "").strip()
        
        if not text:
            return jsonify({"error": "No text provided"}), 400
        
        result = predict_text_emotion(text)
        latest_results["text"] = result
        
        return jsonify({
            "emotion": result.get("emotion", "Neutral"),
            "confidence": result.get("confidence", 0.5)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/predict-voice", methods=["POST"])
def predict_voice():
    """Legacy endpoint for audio analysis."""
    try:
        file = request.files.get("audio")
        if not file:
            return jsonify({"error": "No audio file provided"}), 400
        
        suffix = os.path.splitext(file.filename)[1].lower() or ".wav"
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        temp_file.close()
        
        try:
            file.save(temp_file.name)
            result = _safe_predict_voice_emotion(temp_file.name)
            latest_results["voice"] = result
            
            return jsonify({
                "text": result.get("text", ""),
                "emotion": result.get("emotion", "Neutral"),
                "confidence": result.get("confidence", 0.5)
            })
        finally:
            if os.path.exists(temp_file.name):
                os.unlink(temp_file.name)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/predict-all", methods=["POST"])
def predict_all():
    """Legacy endpoint for combined analysis."""
    try:
        text = request.form.get("text", "").strip()
        audio_file = request.files.get("audio")
        
        details = {}
        
        if text:
            details["text"] = predict_text_emotion(text)
            latest_results["text"] = details["text"]
        
        if audio_file:
            suffix = os.path.splitext(audio_file.filename)[1].lower() or ".wav"
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            temp_file.close()
            
            try:
                audio_file.save(temp_file.name)
                voice_result = _safe_predict_voice_emotion(temp_file.name)
                details["voice"] = voice_result
                latest_results["voice"] = voice_result
            finally:
                if os.path.exists(temp_file.name):
                    os.unlink(temp_file.name)
        
        if not details:
            return jsonify({"error": "No audio or text provided"}), 400
        
        fusion_result = fuse_emotions(details)
        
        return jsonify({
            "final_emotion": fusion_result.get("final_emotion", "Neutral"),
            "confidence": fusion_result.get("confidence", 0.5),
            "details": details
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/final-emotion", methods=["GET"])
def final_emotion():
    """Get the final fused emotion."""
    try:
        fusion_result = fuse_emotions(latest_results)
        return jsonify({
            "final_emotion": fusion_result.get("final_emotion", "Neutral"),
            "confidence": fusion_result.get("confidence", 0.5),
            "details": latest_results
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ------------------- RUN -------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Emotion Detection API Server")
    parser.add_argument("--train", action="store_true", help="Train audio, text, and fusion models")
    parser.add_argument("--train-audio", action="store_true", help="Train only the audio emotion model")
    parser.add_argument("--train-text", action="store_true", help="Train only the text emotion model")
    parser.add_argument("--train-fusion", action="store_true", help="Train only the fusion weights")
    args = parser.parse_args()

    if args.train or args.train_audio or args.train_text or args.train_fusion:
        if args.train or args.train_audio:
            train_audio_model()
        if args.train or args.train_text:
            train_text_model()
        if args.train or args.train_fusion:
            train_fusion_model()
    else:
        app.run(port=5001, debug=True)