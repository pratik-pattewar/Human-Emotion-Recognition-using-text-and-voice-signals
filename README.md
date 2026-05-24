# Multimodal Real-Time Emotion Detection System

This project detects emotions from text and audio using AI models including Grok API for fusion.

## Features

- Text emotion detection using Grok API and transformers
- Audio emotion detection (transcription + analysis)
- Late fusion using Grok API for combining text and audio predictions
- Real-time web interface
- Hidden API structure for security

## Setup

1. Create virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```

3. Set up Grok API key:
   - Get API key from xAI (https://x.ai/)
   - Set environment variable: `export GROK_API_KEY=your_key_here`

4. Run the app:
   ```bash
   python app.py
   ```
   Open browser: http://localhost:5001

## API Structure

The core processing logic is hidden in the `core/` folder for security. Routes do not expose internal folder structures.
