# 🎤 Voice Intelligence System - ML Final Project

A comprehensive audio analysis system combining **Speaker Diarization**, **Speaker Recognition**, **Automatic Speech Recognition (ASR)**, and **Emotion Detection** capabilities.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
  - [Mode 1: Batch Processing](#mode-1-batch-processing)
  - [Mode 2: Interactive Mode](#mode-2-interactive-mode)
  - [Mode 3: Emotion Model Training](#mode-3-emotion-model-training)
- [API Reference](#api-reference)
- [Models Used](#models-used)
- [Training](#training)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## 🌟 Overview

This project provides an end-to-end audio analysis pipeline that can:
- **Identify WHO is speaking** (Speaker Diarization & Recognition)
- **Transcribe WHAT is being said** (Automatic Speech Recognition)
- **Detect HOW they feel** (Emotion Recognition)

The system supports both batch processing of multiple audio files and interactive single-file analysis through a web interface.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎯 **Speaker Diarization** | Automatically segments audio by speaker using PyAnnote |
| 👤 **Speaker Recognition** | Identifies known speakers using ECAPA-TDNN embeddings |
| 📝 **Speech-to-Text** | Transcribes speech using OpenAI Whisper |
| 😊 **Emotion Detection** | Recognizes 6 emotions (Angry, Disgust, Fear, Happy, Neutral, Sad) |
| 🔄 **Unknown Speaker Tracking** | Discovers and tracks new speakers across sessions |
| 🎓 **Model Fine-tuning** | Supports custom training for speaker and emotion models |
| 🌐 **REST API** | FastAPI backend for easy integration |
| 💻 **Web Interface** | User-friendly HTML frontend for interactive analysis |

---

## 📁 Project Structure

```
Finals/
├── backend/
│   ├── app.py                 # FastAPI application server
│   ├── pipeline.py            # Core ML pipeline (diarization, ASR, emotion)
│   └── data/                  # Runtime data directory
│       ├── Chunked_audio/     # Input audio chunks for batch processing
│       ├── known_speakers/    # Reference audio for known speakers
│       ├── discovered_speakers/ # Auto-discovered unknown speakers
│       └── results/           # Analysis output JSON files
│
├── frontend/
│   └── mode2_ui.html          # Web interface for interactive mode
│
├── pretrained_models/
│   ├── emotion_model/
│   │   └── best_emotion_model.pt       # Trained emotion classifier
│   ├── EncoderClassifier-.../          # SpeechBrain speaker encoder
│   │   ├── classifier.ckpt
│   │   ├── embedding_model.ckpt
│   │   ├── hyperparams.yaml
│   │   ├── label_encoder.ckpt
│   │   └── mean_var_norm_emb.ckpt
│   └── MLFinalProject_model/           # Fine-tuned speaker adapter
│       ├── adapter.pt
│       ├── classifier_head.pt
│       └── label_mapping.json
│
└── README.md
```

---

## 📋 Prerequisites

### System Requirements
- **Python**: 3.8 - 3.10 (recommended: 3.9)
- **CUDA**: 11.x or 12.x (for GPU acceleration)
- **RAM**: Minimum 8GB (16GB recommended)
- **Storage**: ~5GB for models

### Hugging Face Token
You need a Hugging Face token for accessing gated models (PyAnnote):
1. Create account at [huggingface.co](https://huggingface.co)
2. Accept terms for [pyannote/speaker-diarization](https://huggingface.co/pyannote/speaker-diarization-3.1)
3. Generate token at [Settings > Access Tokens](https://huggingface.co/settings/tokens)

---

## 🚀 Installation

### 1. Clone/Download the Project
```bash
cd Finals
```

### 2. Create Virtual Environment
```bash
python -m venv venv

# Windows
.\venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118

pip install transformers
pip install speechbrain
pip install pyannote.audio
pip install fastapi uvicorn
pip install python-multipart
pip install scikit-learn
pip install tqdm
pip install pydantic
```

### 4. Set Environment Variable
```bash
# Windows (PowerShell)
$env:HF_TOKEN = "your_huggingface_token_here"

# Windows (CMD)
set HF_TOKEN=your_huggingface_token_here

# Linux/Mac
export HF_TOKEN="your_huggingface_token_here"
```

---

## ⚙️ Configuration

The pipeline uses the following default directories (configurable in `pipeline.py`):

| Variable | Default Path | Description |
|----------|--------------|-------------|
| `INPUT_CHUNKS_DIR` | `backend/data/Chunked_audio` | Input audio files for batch mode |
| `KNOWN_SPK_DIR` | `backend/data/known_speakers` | Known speaker reference audio |
| `OUTPUT_DIR` | `backend/data/results` | Analysis output JSON files |
| `DISCOVERED_SPK_DIR` | `backend/data/discovered_speakers` | Auto-saved unknown speakers |
| `EMOTION_MODEL_DIR` | `pretrained_models/emotion_model` | Emotion model checkpoint |
| `FINETUNED_MODEL_DIR` | `pretrained_models/MLFinalProject_model` | Speaker adapter model |

### Emotion Labels
The system recognizes 6 emotions:
| Code | Emotion |
|------|---------|
| ANG | Angry |
| DIS | Disgust |
| FEA | Fear |
| HAP | Happy |
| NEU | Neutral |
| SAD | Sad |

---

## 🎮 Usage

### Starting the Backend Server

```bash
cd backend
python app.py
```

The server will start at `http://localhost:8000`

### Using the Web Interface

1. Open `frontend/mode2_ui.html` in a web browser
2. Use **Phase 1** to add known speakers
3. Use **Phase 2** to analyze audio files

---

### Mode 1: Batch Processing

Process multiple audio files in the `Chunked_audio` directory.

**Via API:**
```bash
curl -X POST "http://localhost:8000/mode1/batch-process" \
  -F "merge_discovered=false" \
  -F "force_reload_models=false"
```

**Input:** Place `.wav` files in `backend/data/Chunked_audio/`

**Output:** JSON files in `backend/data/results/`

---

### Mode 2: Interactive Mode

#### Add a Known Speaker

Upload a reference audio file to register a new speaker.

**Via Web UI:**
1. Enter speaker name (e.g., "Alice")
2. Upload audio file (WAV/MP3/FLAC/M4A/OGG)
3. Click "Upload and Add Speaker"

**Via API:**
```bash
curl -X POST "http://localhost:8000/mode2/add-speaker" \
  -F "speaker_name=Alice" \
  -F "audio=@/path/to/alice_sample.wav" \
  -F "retrain_speaker_model=false"
```

#### Analyze Single Audio

**Via Web UI:**
1. Select audio file to analyze
2. Click "Upload and Analyze Audio"
3. View results in the table

**Via API:**
```bash
curl -X POST "http://localhost:8000/mode2/analyze-single" \
  -F "audio=@/path/to/conversation.wav" \
  -F "save_unknown=true" \
  -F "force_reload_models=false"
```

**Response Example:**
```json
{
  "segments": [
    {
      "speaker": "Alice",
      "start": 0.5,
      "end": 3.2,
      "text": "Hello, how are you today?",
      "emotion": "HAP",
      "emotion_conf": 0.87
    },
    {
      "speaker": "Unknown_Speaker_1",
      "start": 3.5,
      "end": 6.8,
      "text": "I'm doing great, thanks for asking!",
      "emotion": "NEU",
      "emotion_conf": 0.92
    }
  ]
}
```

---

### Mode 3: Emotion Model Training

Train a custom emotion recognition model using your own dataset.

**Via API:**
```bash
curl -X POST "http://localhost:8000/mode3/train-emotion" \
  -F "epochs=20" \
  -F "batch_size=8" \
  -F "learning_rate=5e-5"
```

**Training Data Structure:**
Place audio files in `backend/data/emotionAudio/AudioMP3/` with filenames containing emotion codes (e.g., `sample_ANG_001.wav`).

---

## 📡 API Reference

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API information and available endpoints |
| POST | `/mode1/batch-process` | Batch process audio files |
| POST | `/mode2/add-speaker` | Add a known speaker |
| POST | `/mode2/analyze-single` | Analyze a single audio file |
| POST | `/mode3/train-emotion` | Train emotion model |

### Request/Response Models

#### SegmentResult
```python
{
    "speaker": str,       # Speaker name or "Unknown_Speaker_N"
    "start": float,       # Start time in seconds
    "end": float,         # End time in seconds
    "text": str,          # Transcribed text
    "emotion": str,       # Emotion label (ANG/DIS/FEA/HAP/NEU/SAD)
    "emotion_conf": float # Confidence score (0.0 - 1.0)
}
```

#### AnalyzeResponse
```python
{
    "segments": List[SegmentResult]
}
```

---

## 🤖 Models Used

| Component | Model | Source |
|-----------|-------|--------|
| **Diarization** | pyannote/speaker-diarization-3.1 | Hugging Face |
| **Speaker Embedding** | ECAPA-TDNN | SpeechBrain |
| **ASR** | openai/whisper-base | Hugging Face |
| **Emotion Base** | facebook/wav2vec2-base | Hugging Face |
| **Emotion Classifier** | Custom trained | Local |

### Model Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Audio Input                             │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│              PyAnnote Diarization Pipeline                   │
│         (Segments audio by different speakers)               │
└──────────────────────────┬──────────────────────────────────┘
                           │
           ┌───────────────┼───────────────┐
           ▼               ▼               ▼
┌──────────────────┐ ┌───────────┐ ┌──────────────────┐
│  ECAPA-TDNN      │ │  Whisper  │ │  Wav2Vec2 +      │
│  Speaker ID      │ │   ASR     │ │  Emotion Head    │
└────────┬─────────┘ └─────┬─────┘ └────────┬─────────┘
         │                 │                │
         ▼                 ▼                ▼
┌─────────────────────────────────────────────────────────────┐
│                    Combined Results                          │
│     { speaker, start, end, text, emotion, confidence }       │
└─────────────────────────────────────────────────────────────┘
```

---

## 🎓 Training

### Fine-tuning Speaker Model

The system can fine-tune an adapter layer for speaker recognition:

```python
from pipeline import finetune_speaker_model

finetune_speaker_model(
    known_dir="path/to/known_speakers",
    save_dir="path/to/save",
    epochs=10,
    batch_size=4,
    learning_rate=1e-4
)
```

### Training Emotion Model

Custom Wav2Vec2-based emotion classifier with attention pooling:

```python
from pipeline import train_emotion_model

train_emotion_model(
    epochs=20,
    batch_size=8,
    learning_rate=5e-5
)
```

**Features:**
- Data augmentation (noise, pitch shift)
- Class-weighted loss for imbalanced data
- Learning rate scheduling with warmup
- Best model checkpoint saving

---

## 🔧 Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| **CUDA out of memory** | Reduce batch size or use CPU (`DEVICE = "cpu"`) |
| **PyAnnote access denied** | Accept terms on Hugging Face and set `HF_TOKEN` |
| **No speakers detected** | Check audio quality and length (min 0.5s per segment) |
| **Model loading fails** | Verify model files exist in `pretrained_models/` |
| **Port 8000 in use** | Change port in `app.py`: `uvicorn.run(..., port=8001)` |

### GPU vs CPU

The system automatically detects CUDA availability:
```python
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

To force CPU usage, modify `pipeline.py`:
```python
DEVICE = torch.device("cpu")
```

### Supported Audio Formats

| Format | Extension |
|--------|-----------|
| WAV | `.wav` |
| MP3 | `.mp3` |
| FLAC | `.flac` |
| M4A | `.m4a` |
| OGG | `.ogg` |

---

## 📊 Performance Tips

1. **Use GPU**: CUDA acceleration significantly speeds up inference
2. **Batch Processing**: Process multiple files together when possible
3. **Audio Quality**: Clean audio improves all model accuracies
4. **Speaker References**: Use 5-10 second clips for best speaker recognition
5. **Model Caching**: Models are loaded once and reused across requests

---

## 🔒 Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `HF_TOKEN` | Hugging Face access token | Yes |
| `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` | PyTorch loading mode (auto-set) | No |

---

## 📄 License

This project is for educational purposes as part of an ML Final Project.

### Third-Party Licenses
- PyAnnote Audio: MIT License
- SpeechBrain: Apache 2.0 License  
- Transformers (Hugging Face): Apache 2.0 License
- PyTorch: BSD License

---

## 👥 Authors

ML Final Project Team

---

## 🙏 Acknowledgments

- [PyAnnote Audio](https://github.com/pyannote/pyannote-audio) for speaker diarization
- [SpeechBrain](https://speechbrain.github.io/) for speaker embeddings
- [Hugging Face](https://huggingface.co/) for Whisper and Wav2Vec2 models
- [FastAPI](https://fastapi.tiangolo.com/) for the web framework
