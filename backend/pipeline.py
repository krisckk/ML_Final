import os
import json
import torch
import torchaudio
import gc
from pathlib import Path
from tqdm import tqdm

import traceback

from transformers import pipeline, Wav2Vec2Processor, Wav2Vec2Model, get_linear_schedule_with_warmup
from speechbrain.inference import EncoderClassifier
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import librosa
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
from collections import Counter
import torch.nn as nn

from torch.serialization import add_safe_globals
import torch.torch_version
from pyannote.audio.core import task as pyannote_task


os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
add_safe_globals([
    torch.torch_version.TorchVersion,  
    pyannote_task.Specifications,      
    pyannote_task.Problem,             
])

from pyannote.audio import Pipeline
# # --- CONFIGURATION ---
# INPUT_CHUNKS_DIR = "D:/MLFinalProject/Chunked_audio"
# KNOWN_SPK_DIR = "D:/MLFinalProject/known_speakers"
# OUTPUT_DIR = "D:/MLFinalProject/results"
# FINETUNED_MODEL_DIR = "D:/MLFinalProject/pretrained_models/MLFinalProject_model"
# DISCOVERED_SPK_DIR = "D:/MLFinalProject/discovered_speakers"
# DISCOVERED_EMBEDS_FILE = "D:/MLFinalProject/discovered_speakers/embeddings.pt"
# INTERACTIVE_OUTPUT_DIR = "D:/MLFinalProject/results/interactive"
# EMOTION_TRAINING_DIR = "D:/MLFinalProject/emotionAudio/AudioMP3"
# EMOTION_MODEL_DIR = "D:/MLFinalProject/pretrained_models/emotion_model"

# --- CONFIGURATION (cloud-friendly) ---
import os
from pathlib import Path

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
PRETRAINED_DIR = BASE_DIR / "pretrained_models"


HF_TOKEN = os.getenv("HF_TOKEN")





INPUT_CHUNKS_DIR = str(DATA_DIR / "Chunked_audio")
KNOWN_SPK_DIR = str(DATA_DIR / "known_speakers")
OUTPUT_DIR = str(DATA_DIR / "results")
FINETUNED_MODEL_DIR = str(PRETRAINED_DIR / "MLFinalProject_model")
DISCOVERED_SPK_DIR = str(DATA_DIR / "discovered_speakers")
DISCOVERED_EMBEDS_FILE = str(DATA_DIR / "discovered_speakers" / "embeddings.pt")
INTERACTIVE_OUTPUT_DIR = str(DATA_DIR / "results" / "interactive")


EMOTION_TRAINING_DIR = str(DATA_DIR / "emotionAudio" / "AudioMP3")
EMOTION_MODEL_DIR = str(PRETRAINED_DIR / "emotion_model")



# Emotion mapping
EMOTION_MAP = {
    "ANG": 0,  # Angry
    "DIS": 1,  # Disgust
    "FEA": 2,  # Fear
    "HAP": 3,  # Happy
    "NEU": 4,  # Neutral
    "SAD": 5   # Sad
}
EMOTION_LABELS = list(EMOTION_MAP.keys())

# ============= EMOTION MODEL CLASSES =============
class AttentionPooling(nn.Module):
    """Attention pooling layer for Wav2Vec2 features"""
    def __init__(self, hidden_size=768):
        super().__init__()
        self.attention = nn.Linear(hidden_size, 1)
    
    def forward(self, hidden_states):
        # hidden_states: (batch, seq_len, hidden_size)
        attention_weights = torch.softmax(self.attention(hidden_states), dim=1)
        pooled = torch.sum(attention_weights * hidden_states, dim=1)
        return pooled

class EmotionModel(nn.Module):
    """Custom Wav2Vec2 emotion recognition model"""
    def __init__(self, num_labels=6, hidden_size=768):
        super().__init__()
        self.wav2vec2 = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        self.attention_pooling = AttentionPooling(hidden_size)
        
        # 3-layer classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_labels)
        )
    
    def forward(self, input_values, attention_mask=None):
        outputs = self.wav2vec2(input_values, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        pooled = self.attention_pooling(hidden_states)
        logits = self.classifier(pooled)
        return logits

class EmotionDataset(Dataset):
    """Dataset for emotion recognition training"""
    def __init__(self, audio_dir, processor, max_length=16000*5, augment=False):
        self.processor = processor
        self.max_length = max_length
        self.augment = augment
        self.samples = []
        
        # Parse all audio files with emotion labels
        audio_path = Path(audio_dir)
        for audio_file in audio_path.rglob("*.mp3"):
            try:
                # Expected format: {speaker}_{id}_{EMOTION}_{other}.mp3
                parts = audio_file.stem.split("_")
                if len(parts) < 3:
                    continue
                
                emotion = parts[2].upper()
                if emotion in EMOTION_MAP:
                    self.samples.append((str(audio_file), EMOTION_MAP[emotion]))
            except Exception as e:
                continue
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        audio_path, label = self.samples[idx]
        
        try:
            # Load audio
            waveform, sr = torchaudio.load(audio_path)
            
            # Convert to mono
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
            
            # Resample to 16kHz
            if sr != 16000:
                resampler = torchaudio.transforms.Resample(sr, 16000)
                waveform = resampler(waveform)
            
            # Apply augmentation if enabled
            if self.augment:
                waveform = self._augment(waveform)
            
            # Pad or truncate
            if waveform.shape[1] > self.max_length:
                waveform = waveform[:, :self.max_length]
            else:
                padding = self.max_length - waveform.shape[1]
                waveform = F.pad(waveform, (0, padding))
            
            # Process with Wav2Vec2 processor
            inputs = self.processor(
                waveform.squeeze(0).numpy(),
                sampling_rate=16000,
                return_tensors="pt",
                padding=True
            )
            
            return {
                "input_values": inputs.input_values.squeeze(0),
                "attention_mask": inputs.attention_mask.squeeze(0) if hasattr(inputs, "attention_mask") else torch.ones(inputs.input_values.shape[1]),
                "label": torch.tensor(label, dtype=torch.long)
            }
        except Exception as e:
            # Return None for failed samples - will be filtered by collate_fn
            return None
    
    def _augment(self, waveform):
        """Apply simple augmentation"""
        # Volume adjustment
        if torch.rand(1) > 0.5:
            gain = torch.rand(1) * 0.4 + 0.8  # 0.8 to 1.2
            waveform = waveform * gain
        
        # Add noise
        if torch.rand(1) > 0.5:
            noise = torch.randn_like(waveform) * 0.005
            waveform = waveform + noise
        
        return waveform

def collate_emotion_batch(batch):
    """Custom collate function to filter out None values from failed audio loads"""
    # Filter out None values
    batch = [item for item in batch if item is not None]
    
    if len(batch) == 0:
        return None
    
    # Stack tensors
    return {
        "input_values": torch.stack([item["input_values"] for item in batch]),
        "attention_mask": torch.stack([item["attention_mask"] for item in batch]),
        "label": torch.stack([item["label"] for item in batch])
    }

def load_custom_emotion_model():
    """Load trained custom emotion model if available"""
    model_path = Path(EMOTION_MODEL_DIR) / "best_emotion_model.pt"
    
    if not model_path.exists():
        return None, None
    
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load processor and model
        processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
        model = EmotionModel(num_labels=len(EMOTION_MAP)).to(device)
        
        # Load saved weights
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        print("✅ Custom emotion model loaded successfully!")
        return model, processor
    except Exception as e:
        print(f"⚠️ Failed to load custom emotion model: {e}")
        return None, None

def predict_emotion_custom(audio_crop, sample_rate, emotion_model, emotion_processor):
    """Predict emotion using custom trained model"""
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Convert to mono if needed
        if audio_crop.shape[0] > 1:
            audio_crop = torch.mean(audio_crop, dim=0, keepdim=True)
        
        # Resample if needed
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            audio_crop = resampler(audio_crop)
        
        # Process audio
        inputs = emotion_processor(
            audio_crop.squeeze(0).cpu().numpy(),
            sampling_rate=16000,
            return_tensors="pt",
            padding=True
        )
        
        input_values = inputs.input_values.to(device)
        attention_mask = inputs.attention_mask.to(device) if hasattr(inputs, "attention_mask") else None
        
        # Get prediction
        with torch.no_grad():
            logits = emotion_model(input_values, attention_mask)
            pred_id = torch.argmax(logits, dim=1).item()
        
        emotion_label = EMOTION_LABELS[pred_id]
        confidence = torch.softmax(logits, dim=1)[0][pred_id].item()
        
        return emotion_label, confidence
    except Exception as e:
        return "unknown", 0.0

def validate_audio_file(audio_path):
    """Validate if the audio file exists and is a valid format"""
    path = Path(audio_path)
    if not path.exists():
        print(f"❌ File not found: {audio_path}")
        return False
    
    if path.suffix.lower() not in ['.wav', '.mp3', '.flac', '.m4a', '.ogg']:
        print(f"❌ Unsupported format: {path.suffix}. Use .wav, .mp3, .flac, .m4a, or .ogg")
        return False
    
    return True

def add_speaker_interactively(audio_path, speaker_name):
    """Add a single speaker to known_speakers folder"""
    if not validate_audio_file(audio_path):
        return False
    
    try:
        # Load and convert audio
        signal, sr = torchaudio.load(audio_path)
        
        # Convert to mono if needed
        if signal.shape[0] > 1:
            signal = torch.mean(signal, dim=0, keepdim=True)
        
        # Resample to 16kHz if needed
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            signal = resampler(signal)
            sr = 16000
        
        # Save to known_speakers folder
        known_dir = Path(KNOWN_SPK_DIR)
        known_dir.mkdir(parents=True, exist_ok=True)
        
        output_path = known_dir / f"{speaker_name}.wav"
        torchaudio.save(str(output_path), signal, sr)
        
        print(f"✅ Added {speaker_name} to known speakers")
        return True
        
    except Exception as e:
        print(f"❌ Error processing audio: {e}")
        return False

def analyze_single_audio(audio_path, models, known_embeds, adapter, discovered_embeds=None, save_unknown=False):
    """Analyze a single audio file and return results"""
    if not validate_audio_file(audio_path):
        print(f"[DEBUG] validate_audio_file({audio_path}) returned False")
        return []
    
    # Unpack models
    if len(models) == 7:
        diar, spk_rec, asr, emo_pipeline, _, emotion_model, emotion_processor = models
    else:
        diar, spk_rec, asr, emo_pipeline = models[:4]
        emotion_model = None
        emotion_processor = None
    
    use_custom_emotion = emotion_model is not None
    
    # try:
    #     waveform, sample_rate = torchaudio.load(audio_path)
        
    #     # Run Diarization
    #     print("🔍 Analyzing audio...")
    #     diarization = diar(audio_path)
        
    #     results = []
    #     unknown_embeds = {}
    #     unknown_counter = 1
    #     newly_discovered = []
        
    #     for turn, _, local_spk in diarization.itertracks(yield_label=True):
    #         if (turn.end - turn.start) < 0.5:
    #             continue
            
    #         # Crop Audio
    #         start_sample = int(turn.start * sample_rate)
    #         end_sample = int(turn.end * sample_rate)
    #         crop = waveform[:, start_sample:end_sample]
            
    #         # Identify Speaker
    #         real_name, curr_emb = identify_speaker(
    #             crop, spk_rec, known_embeds, adapter, unknown_embeds, discovered_embeds
    #         )
            
    #         if real_name == "Unknown":
    #             unknown_id = f"Unknown_Speaker_{unknown_counter}"
    #             unknown_counter += 1
    #             if curr_emb is not None:
    #                 unknown_embeds[unknown_id] = curr_emb
    #                 if save_unknown:
    #                     newly_discovered.append((unknown_id, curr_emb, crop, sample_rate))
    #             real_name = unknown_id
            
    #         # ASR & Emotion
    #         try:
    #             text = asr({"raw": crop[0].numpy(), "sampling_rate": sample_rate})["text"]
    #         except:
    #             text = ""
            
    #         # Emotion detection
    #         try:
    #             if use_custom_emotion:
    #                 top_emo, score = predict_emotion_custom(crop, sample_rate, emotion_model, emotion_processor)
    #             else:
    #                 emo = emo_pipeline({"raw": crop[0].numpy(), "sampling_rate": sample_rate})
    #                 top_emo = emo[0]["label"]
    #                 score = emo[0]["score"]
    #         except:
    #             top_emo = "unknown"
    #             score = 0.0
            
    #         results.append({
    #             "speaker": real_name,
    #             "start": round(turn.start, 2),
    #             "end": round(turn.end, 2),
    #             "text": text,
    #             "emotion": top_emo,
    #             "emotion_conf": round(score, 2)
    #         })
        
    #     # Save discovered speakers if requested
    #     if save_unknown:
    #         for unknown_id, emb, audio_crop, sr in newly_discovered:
    #             save_discovered_speaker(unknown_id, emb, audio_crop, sr)
        
    #     return results
        
    # except Exception as e:
    #     print(f"❌ Error analyzing audio: {e}")
    #     return None

    try:
        waveform, sample_rate = torchaudio.load(audio_path)

        print("🔍 Analyzing audio...")
        diar_output = diar(audio_path)

    
        annotation = diar_output.speaker_diarization

        results = []
        unknown_embeds = {}
        unknown_counter = 1
        newly_discovered = []

        for turn, _, local_spk in annotation.itertracks(yield_label=True):
            if (turn.end - turn.start) < 0.5:
                continue

            start_sample = int(turn.start * sample_rate)
            end_sample = int(turn.end * sample_rate)
            crop = waveform[:, start_sample:end_sample]

            real_name, curr_emb = identify_speaker(
                crop, spk_rec, known_embeds, adapter, unknown_embeds, discovered_embeds
            )

            if real_name == "Unknown":
                unknown_id = f"Unknown_Speaker_{unknown_counter}"
                unknown_counter += 1
                if curr_emb is not None:
                    unknown_embeds[unknown_id] = curr_emb
                    if save_unknown:
                        newly_discovered.append((unknown_id, curr_emb, crop, sample_rate))
                real_name = unknown_id

            # ASR
            try:
                text = asr({"raw": crop[0].numpy(), "sampling_rate": sample_rate})["text"]
            except Exception as e:
                print(f"[WARN] ASR failed on segment: {e}")
                text = ""

            # Emotion
            try:
                if use_custom_emotion:
                    top_emo, score = predict_emotion_custom(
                        crop, sample_rate, emotion_model, emotion_processor
                    )
                else:
                    emo = emo_pipeline({"raw": crop[0].numpy(), "sampling_rate": sample_rate})
                    top_emo = emo[0]["label"]
                    score = emo[0]["score"]
            except Exception as e:
                print(f"[WARN] Emotion failed on segment: {e}")
                top_emo = "unknown"
                score = 0.0

            results.append({
                "speaker": real_name,
                "start": round(turn.start, 2),
                "end": round(turn.end, 2),
                "text": text,
                "emotion": top_emo,
                "emotion_conf": round(score, 2),
            })

        if save_unknown:
            for unknown_id, emb, audio_crop, sr in newly_discovered:
                save_discovered_speaker(unknown_id, emb, audio_crop, sr)

        return results


    except Exception as e:
        print("❌ Error analyzing audio:")
        traceback.print_exc()   
        raise

#something wrong but can run
# def analyze_single_audio(audio_path, models, known_embeds, adapter,
#                          discovered_embeds=None, save_unknown=False):
#     """
#     Analyze a single audio file and return diarization + ASR + emotion results.

#     Parameters
#     ----------
#     audio_path : str
#         Path to the audio file.
#     models : tuple
#         (diar, spk_rec, asr, emo_pipeline[, adapter, emotion_model, emotion_processor])
#     known_embeds : dict
#         Dict of known speaker embeddings.
#     adapter : torch.nn.Module or None
#         Optional adapter layer for speaker embeddings.
#     discovered_embeds : dict or None
#         Previously discovered unknown speakers.
#     save_unknown : bool
#         Whether to persist newly discovered unknown speakers.

#     Returns
#     -------
#     list[dict] or None
#         List of segment dicts, or None on failure.
#     """
#     # 檢查檔案是否存在 & 格式正確
#     if not validate_audio_file(audio_path):
#         return None

#     # 解析 models
#     if len(models) == 7:
#         diar, spk_rec, asr, emo_pipeline, _, emotion_model, emotion_processor = models
#     else:
#         diar, spk_rec, asr, emo_pipeline = models[:4]
#         emotion_model = None
#         emotion_processor = None

#     use_custom_emotion = emotion_model is not None

#     try:
#         # 讀整段 waveform，後面切片用
#         waveform, sample_rate = torchaudio.load(audio_path)

#         # --- Diarization ---
#         print("🔍 Analyzing audio...")
#         diarization = diar(audio_path)

#         # pyannote.audio 4.x：Pipeline 回傳 DiarizeOutput
#         # 真正的 Annotation 在 .speaker_diarization
#         if hasattr(diarization, "speaker_diarization"):
#             ann = diarization.speaker_diarization
#         # 某些版本可能叫 annotation
#         elif hasattr(diarization, "annotation"):
#             ann = diarization.annotation
#         else:
#             # 舊版 (2.x / 3.x) 直接回傳 Annotation
#             ann = diarization

#         results = []
#         unknown_embeds = {}
#         unknown_counter = 1
#         newly_discovered = []

#         # 逐段處理每個說話區間
#         for turn, _, local_spk in ann.itertracks(yield_label=True):
#             # 太短的段落就忽略
#             if (turn.end - turn.start) < 0.5:
#                 continue

#             # 切出這一段音訊
#             start_sample = int(turn.start * sample_rate)
#             end_sample = int(turn.end * sample_rate)
#             crop = waveform[:, start_sample:end_sample]

#             # --- 說話人辨識 ---
#             real_name, curr_emb = identify_speaker(
#                 crop, spk_rec, known_embeds, adapter,
#                 unknown_embeds, discovered_embeds
#             )

#             # 新的 unknown speaker
#             if real_name == "Unknown":
#                 unknown_id = f"Unknown_Speaker_{unknown_counter}"
#                 unknown_counter += 1

#                 if curr_emb is not None:
#                     unknown_embeds[unknown_id] = curr_emb
#                     if save_unknown:
#                         newly_discovered.append(
#                             (unknown_id, curr_emb, crop, sample_rate)
#                         )

#                 real_name = unknown_id

#             # --- ASR (Whisper) ---
#             try:
#                 text = asr({
#                     "raw": crop[0].numpy(),
#                     "sampling_rate": sample_rate
#                 })["text"]
#             except Exception:
#                 text = ""

#             # --- Emotion ---
#             try:
#                 if use_custom_emotion:
#                     top_emo, score = predict_emotion_custom(
#                         crop, sample_rate, emotion_model, emotion_processor
#                     )
#                 else:
#                     emo = emo_pipeline({
#                         "raw": crop[0].numpy(),
#                         "sampling_rate": sample_rate
#                     })
#                     top_emo = emo[0]["label"]
#                     score = emo[0]["score"]
#             except Exception:
#                 top_emo = "unknown"
#                 score = 0.0

#             # 收集結果
#             results.append({
#                 "speaker": real_name,
#                 "start": round(turn.start, 2),
#                 "end": round(turn.end, 2),
#                 "text": text,
#                 "emotion": top_emo,
#                 "emotion_conf": round(score, 2)
#             })

#         # --- 儲存新發現的 unknown speaker ---
#         if save_unknown:
#             for unknown_id, emb, audio_crop, sr in newly_discovered:
#                 save_discovered_speaker(unknown_id, emb, audio_crop, sr)

#         return results

#     except Exception as e:
#         print(f"❌ Error analyzing audio: {e}")
#         return None


def print_analysis_results(results, audio_path):
    """Pretty print analysis results"""
    print("\n" + "="*60)
    print(f"📊 Analysis Results for: {Path(audio_path).name}")
    print("="*60)
    
    if not results:
        print("⚠️ No speech detected in audio")
        return
    
    for i, segment in enumerate(results, 1):
        print(f"\n━━━ Segment {i} ━━━")
        print(f"🎤 Speaker: {segment['speaker']}")
        print(f"📝 Transcript: \"{segment['text']}\"")
        print(f"😊 Emotion: {segment['emotion']} (confidence: {segment['emotion_conf']*100:.0f}%)")
        print(f"⏱️  Time: {segment['start']}s - {segment['end']}s")
    
    print("\n" + "="*60)

def save_interactive_results(results, audio_path):
    """Save interactive analysis results to JSON"""
    output_dir = Path(INTERACTIVE_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate timestamped filename
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    audio_name = Path(audio_path).stem
    output_file = output_dir / f"{audio_name}_{timestamp}.json"
    
    with open(output_file, "w", encoding='utf-8') as f:
        json.dump({
            "source_audio": str(audio_path),
            "analysis_time": timestamp,
            "segments": results
        }, f, indent=2)
    
    print(f"💾 Results saved to: {output_file}")
    return output_file

def interactive_training_phase():
    """Interactive phase for adding known speakers"""
    print("\n" + "="*60)
    print("📚 TRAINING PHASE - Add Known Speakers")
    print("="*60)
    print("Instructions:")
    print("  - Provide audio files with speaker labels")
    print("  - Type 'done' when finished adding speakers")
    print("  - Model will be trained automatically after\n")
    
    added_speakers = []
    
    while True:
        audio_path = input("Enter audio path (or 'done' to finish): ").strip().strip('"')
        
        if audio_path.lower() == 'done':
            break
        
        if not audio_path:
            continue
        
        speaker_name = input("Enter speaker name for this audio: ").strip()
        
        if not speaker_name:
            print("⚠️ Speaker name cannot be empty")
            continue
        
        if add_speaker_interactively(audio_path, speaker_name):
            added_speakers.append(speaker_name)
    
    if added_speakers:
        print(f"\n✅ Added {len(added_speakers)} speaker(s): {', '.join(added_speakers)}")
        return True
    else:
        print("\n⚠️ No speakers were added")
        return False

def interactive_testing_phase(models, known_embeds, adapter, discovered_embeds):
    """Interactive phase for testing/analyzing audio files"""
    print("\n" + "="*60)
    print("🔬 TESTING PHASE - Analyze Audio Files")
    print("="*60)
    print("Instructions:")
    print("  - Provide audio files to analyze")
    print("  - Results will show speaker, transcript, and emotion")
    print("  - Type 'quit' to exit\n")
    
    while True:
        audio_path = input("Enter audio path to analyze (or 'quit' to exit): ").strip().strip('"')
        
        if audio_path.lower() == 'quit':
            break
        
        if not audio_path:
            continue
        
        # Analyze the audio
        results = analyze_single_audio(audio_path, models, known_embeds, adapter, discovered_embeds, save_unknown=True)
        
        if results:
            # Print results
            print_analysis_results(results, audio_path)
            
            # Save results
            save_interactive_results(results, audio_path)
            
            # Check for unknown speakers
            unknown_count = sum(1 for r in results if r['speaker'].startswith('Unknown_Speaker_'))
            if unknown_count > 0:
                print(f"\n💡 Detected {unknown_count} unknown speaker(s)")
                add_unknown = input("Add unknown speaker(s) to training data? (y/n): ").strip().lower()
                if add_unknown == 'y':
                    print("✅ Unknown speakers saved to discovered_speakers/")
                    print("   Run the script again and merge to retrain the model")
        
        print("\n" + "-"*60 + "\n")
    
    print("\n👋 Exiting testing phase")

def interactive_mode():
    """Main handler for interactive mode"""
    print("\n" + "="*60)
    print("🎯 INTERACTIVE MODE")
    print("="*60)
    
    # Training Phase
    speakers_added = interactive_training_phase()
    
    if speakers_added:
        # Force retrain with new speakers
        print("\n🔄 Training model with new speakers...")
        if os.path.exists(os.path.join(FINETUNED_MODEL_DIR, "adapter.pt")):
            os.remove(os.path.join(FINETUNED_MODEL_DIR, "adapter.pt"))
        
        finetune_speaker_model(KNOWN_SPK_DIR, FINETUNED_MODEL_DIR, epochs=10)
    else:
        # Check if model exists
        if not os.path.exists(os.path.join(FINETUNED_MODEL_DIR, "adapter.pt")):
            print("\n⚠️ No trained model found and no speakers added.")
            print("Please add at least one speaker to train the model.")
            return
    
    # Load models
    print("\n🚀 Loading models...")
    models = setup_models(use_finetuned=True, use_custom_emotion=True)
    adapter = models[4] if len(models) > 4 else None
    
    # Load speaker embeddings
    known_embeds = load_known_speakers(models[1], KNOWN_SPK_DIR, adapter)
    discovered_embeds = load_discovered_speakers()
    
    # Testing Phase
    interactive_testing_phase(models, known_embeds, adapter, discovered_embeds)

class SpeakerDataset(Dataset):
    """Dataset for fine-tuning speaker recognition model"""
    def __init__(self, known_dir, max_length=160000):  # 10 seconds at 16kHz
        self.audio_files = list(Path(known_dir).glob("*.wav"))
        self.labels = [f.stem for f in self.audio_files]
        self.label_to_idx = {label: idx for idx, label in enumerate(set(self.labels))}
        self.max_length = max_length
        
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx):
        audio_path = self.audio_files[idx]
        signal, fs = torchaudio.load(audio_path)
        label = self.labels[idx]
        
        # Convert to mono if stereo
        if signal.shape[0] > 1:
            signal = torch.mean(signal, dim=0, keepdim=True)
        
        # Pad or truncate to max_length
        if signal.shape[1] > self.max_length:
            signal = signal[:, :self.max_length]
        elif signal.shape[1] < self.max_length:
            padding = self.max_length - signal.shape[1]
            signal = torch.nn.functional.pad(signal, (0, padding), mode='constant', value=0)
        
        return signal, self.label_to_idx[label]

def finetune_speaker_model(known_dir, save_dir, epochs=10, batch_size=4, learning_rate=1e-4):
    """Fine-tune the speaker recognition model on your local dataset"""
    print("🎯 Starting fine-tuning process...")
    device=DEVICE
    
    # Load pretrained model
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        run_opts={"device": str(device)}
    )
    
    # Prepare dataset
    dataset = SpeakerDataset(known_dir)
    if len(dataset) == 0:
        print("⚠️ No training data found! Skipping fine-tuning.")
        return classifier
    
    num_classes = len(dataset.label_to_idx)
    print(f"📊 Training on {len(dataset)} samples from {num_classes} speakers")
    
    # Instead of backprop through ECAPA (which has issues), we'll:
    # 1. Extract embeddings from all training samples
    # 2. Train a simple adapter layer on top
    
    print("📦 Extracting embeddings from training data...")
    all_embeddings = []
    all_labels = []
    
    classifier.mods.eval()
    with torch.no_grad():
        for i in tqdm(range(len(dataset)), desc="Extracting embeddings"):
            signal, label = dataset[i]
            signal = signal.to(device)
            
            # Get embedding
            emb = classifier.encode_batch(signal)
            # Squeeze to remove extra dimensions: (1, 1, 192) -> (192,)
            emb = emb.squeeze()
            all_embeddings.append(emb.cpu())
            all_labels.append(label)
    
    # Stack into tensors
    all_embeddings = torch.stack(all_embeddings, dim=0).to(device)
    all_labels = torch.tensor(all_labels, dtype=torch.long).to(device)
    
    # Train adapter layer
    embedding_dim = all_embeddings.shape[1]
    adapter = torch.nn.Sequential(
        torch.nn.Linear(embedding_dim, 256),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.2),
        torch.nn.Linear(256, embedding_dim)
    ).to(device)
    
    classifier_head = torch.nn.Linear(embedding_dim, num_classes).to(device)
    
    # Setup optimizer for adapter and classifier
    optimizer = optim.Adam(list(adapter.parameters()) + list(classifier_head.parameters()), lr=learning_rate)
    criterion = torch.nn.CrossEntropyLoss()
    
    # Create mini-batches
    dataset_size = len(all_labels)
    indices = torch.randperm(dataset_size)
    
    print("🏋️ Training adapter layer...")
    adapter.train()
    classifier_head.train()
    
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        
        # Shuffle data
        indices = torch.randperm(dataset_size)
        
        num_batches = (dataset_size + batch_size - 1) // batch_size
        for batch_idx in tqdm(range(num_batches), desc=f"Epoch {epoch+1}/{epochs}"):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, dataset_size)
            batch_indices = indices[start_idx:end_idx]
            
            batch_embeddings = all_embeddings[batch_indices]
            batch_labels = all_labels[batch_indices]
            
            optimizer.zero_grad()
            
            # Pass through adapter
            adapted_embeddings = adapter(batch_embeddings)
            
            # Classification
            outputs = classifier_head(adapted_embeddings)
            loss = criterion(outputs, batch_labels)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += batch_labels.size(0)
            correct += (predicted == batch_labels).sum().item()
        
        avg_loss = total_loss / num_batches
        accuracy = 100 * correct / total
        print(f"Epoch {epoch+1}: Loss = {avg_loss:.4f}, Accuracy = {accuracy:.2f}%")
    
    # Save the fine-tuned model
    print(f"💾 Saving fine-tuned model to {save_dir}")
    os.makedirs(save_dir, exist_ok=True)
    
    # Save the adapter and classifier head
    torch.save(adapter.state_dict(), os.path.join(save_dir, "adapter.pt"))
    torch.save(classifier_head.state_dict(), os.path.join(save_dir, "classifier_head.pt"))
    
    # Save label mapping
    with open(os.path.join(save_dir, "label_mapping.json"), "w") as f:
        json.dump(dataset.label_to_idx, f, indent=2)
    
    print("✅ Fine-tuning completed and model saved!")
    return classifier, adapter

def setup_models(use_finetuned=True, use_custom_emotion=True):
    #device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device=DEVICE
    print(f"🚀 Loading models on {device}...")
    print("HF_TOKEN prefix:", HF_TOKEN[:8] if HF_TOKEN else None)

    # 1. Diarization (Who spoke when?)
    diarization = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1", 
        #use_auth_token=HF_TOKEN
        token=HF_TOKEN
    ).to(device)

    # 2. Speaker Recognition (The Fingerprint Matcher)
    spk_classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        run_opts={"device": str(device)} 
    )
    
    
    # Load adapter if fine-tuned model exists
    adapter = None
    if use_finetuned and os.path.exists(os.path.join(FINETUNED_MODEL_DIR, "adapter.pt")):
        print("🎯 Loading fine-tuned adapter layer...")
        embedding_dim = 192
        adapter = torch.nn.Sequential(
            torch.nn.Linear(embedding_dim, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(256, embedding_dim)
        ).to(device)
        # adapter.load_state_dict(torch.load(os.path.join(FINETUNED_MODEL_DIR, "adapter.pt")))
        adapter_state = torch.load(
        os.path.join(FINETUNED_MODEL_DIR, "adapter.pt"),
        map_location=device           # ★ 關鍵
        )
        adapter.eval()
        print("✅ Fine-tuned adapter loaded successfully!")

    # 3. ASR (Speech to Text)
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-small", device=-1)
    
    # 4. Emotion (Sentiment) - Try custom model first
    emotion_model = None
    emotion_processor = None
    
    if use_custom_emotion:
        emotion_model, emotion_processor = load_custom_emotion_model()
    
    if emotion_model is None:
        print("📦 Using pretrained emotion model...")
        emotion_pipeline = pipeline("audio-classification", model="superb/wav2vec2-base-superb-er", device=-1)
        return diarization, spk_classifier, asr, emotion_pipeline, adapter, None, None
    else:
        return diarization, spk_classifier, asr, None, adapter, emotion_model, emotion_processor

# def load_known_speakers(classifier, known_dir, adapter=None):
#     """Pre-calculates embeddings for all known speakers (FEE013, etc.)"""
#     print("🧠 Memorizing known speakers...")
#     known_embeds = {}
#     # Look for all wav files in the known_speakers folder
#     files = list(Path(known_dir).glob("*.wav"))
    
#     if not files:
#         print("⚠️ WARNING: No known speakers found! Output will be 'Unknown'.")

#     for f in files:
#         try:
#             signal, fs = torchaudio.load(f)
#             # Move to CUDA for fast encoding
#             signal = signal.to(DEVICE)
#             with torch.no_grad():
#                 emb = classifier.encode_batch(signal)
#                 # Apply adapter if available
#                 if adapter is not None:
#                     emb = adapter(emb)
#             # Store as (1, 192) tensor
#             known_embeds[f.stem] = emb
#         except Exception as e:
#             print(f"Skipped {f.name}: {e}")
            
#     print(f"✅ Memorized {len(known_embeds)} unique speakers.")
#     return known_embeds

def load_known_speakers(classifier, known_dir, adapter=None):
    print("🧠 Memorizing known speakers...")

    known_dir = Path(known_dir)
    # 遞迴抓所有 .wav
    wav_files = list(known_dir.rglob("*.flac")) + list(known_dir.rglob("*.wav")) + list(known_dir.rglob("*.mp3")) + list(known_dir.rglob("*.m4a")) + list(known_dir.rglob("*.ogg"))

    if not wav_files:
        print(f"⚠️ WARNING: No known speakers found in {known_dir}! Output will be 'Unknown'.")
        return {}

    tmp_embeds = {}   # {speaker_name: [emb1, emb2, ...]}

    for f in wav_files:
        try:
            signal, fs = torchaudio.load(f)
            signal = signal.to(DEVICE)

            with torch.no_grad():
                emb = classifier.encode_batch(signal)
                if adapter is not None:
                    emb = adapter(emb)

            if f.parent == known_dir:
                speaker_name = f.stem          
            else:
                speaker_name = f.parent.name   

            if speaker_name not in tmp_embeds:
                tmp_embeds[speaker_name] = []
            tmp_embeds[speaker_name].append(emb)

        except Exception as e:
            print(f"⚠️ Skipped {f}: {e}")

    known_embeds = {}
    for spk, emb_list in tmp_embeds.items():
        if len(emb_list) == 1:
            known_embeds[spk] = emb_list[0]
        else:
            stacked = torch.stack(emb_list, dim=0)  
            known_embeds[spk] = torch.mean(stacked, dim=0)

    print(f"✅ Memorized {len(known_embeds)} unique speakers: {list(known_embeds.keys())}")
    return known_embeds

def load_discovered_speakers():
    """Load previously discovered speakers from disk"""
    discovered_embeds = {}
    embeds_file = Path(DISCOVERED_EMBEDS_FILE)
    
    if embeds_file.exists():
        try:
            data = torch.load(embeds_file, map_location='cpu')
            discovered_embeds = data.get('embeddings', {})
            print(f"📂 Loaded {len(discovered_embeds)} previously discovered speakers")
        except Exception as e:
            print(f"⚠️ Could not load discovered speakers: {e}")
    
    return discovered_embeds

def save_discovered_speaker(speaker_id, embedding, audio_crop, sample_rate):
    """Save a newly discovered speaker's audio and embedding"""
    # Create directory structure
    speaker_dir = Path(DISCOVERED_SPK_DIR) / speaker_id
    speaker_dir.mkdir(parents=True, exist_ok=True)
    
    # Save audio clip
    audio_np = audio_crop.squeeze().cpu().numpy()
    audio_path = speaker_dir / f"{speaker_id}_sample_{len(list(speaker_dir.glob('*.wav')))}.wav"
    torchaudio.save(str(audio_path), audio_crop.cpu(), sample_rate)
    
    # Load existing embeddings or create new dict
    embeds_file = Path(DISCOVERED_EMBEDS_FILE)
    embeds_file.parent.mkdir(parents=True, exist_ok=True)
    
    if embeds_file.exists():
        data = torch.load(embeds_file, map_location='cpu')
        all_embeddings = data.get('embeddings', {})
        audio_samples = data.get('audio_samples', {})
    else:
        all_embeddings = {}
        audio_samples = {}
    
    # Add/update this speaker
    all_embeddings[speaker_id] = embedding.cpu()
    if speaker_id not in audio_samples:
        audio_samples[speaker_id] = []
    audio_samples[speaker_id].append(str(audio_path))
    
    # Save updated database
    torch.save({
        'embeddings': all_embeddings,
        'audio_samples': audio_samples
    }, embeds_file)
    
    print(f"💾 Saved {speaker_id} to {speaker_dir}")

def train_emotion_model(epochs=20, batch_size=8, learning_rate=5e-5):
    """Train custom Wav2Vec2 emotion recognition model"""
    print("\n🎭 Starting emotion model training...")
    
    # Check if training data exists
    emotion_dir = Path(EMOTION_TRAINING_DIR)
    if not emotion_dir.exists() or not any(emotion_dir.rglob("*.mp3")):
        print(f"❌ No training data found in {EMOTION_TRAINING_DIR}")
        print("   Expected format: {speaker}_{id}_{EMOTION}_{other}.mp3")
        print(f"   Valid emotions: {', '.join(EMOTION_LABELS)}")
        return
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Using device: {device}")
    
    # Initialize processor and model
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
    model = EmotionModel(num_labels=len(EMOTION_MAP)).to(device)
    
    # Create datasets
    print("📊 Loading training data...")
    full_dataset = EmotionDataset(EMOTION_TRAINING_DIR, processor, augment=True)
    
    if len(full_dataset) == 0:
        print("❌ No valid emotion-labeled audio files found!")
        return
    
    # Show class distribution
    emotion_counts = Counter([label for _, label in full_dataset.samples])
    print("\n📊 Emotion Distribution:")
    for emotion, count in sorted(emotion_counts.items(), key=lambda x: EMOTION_LABELS[x[0]]):
        print(f"   {EMOTION_LABELS[emotion]}: {count} samples ({count/len(full_dataset)*100:.1f}%)")
    
    # Show sample filenames
    print("\n📂 Sample filenames:")
    for i in range(min(5, len(full_dataset.samples))):
        filepath, label = full_dataset.samples[i]
        filename = Path(filepath).name
        print(f"   {filename} → {EMOTION_LABELS[label]}")
    
    # Split into train/val (80/20)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )
    
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")
    
    # Create data loaders with custom collate function
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=0,
        collate_fn=collate_emotion_batch
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=0,
        collate_fn=collate_emotion_batch
    )
    
    # Compute class weights for balanced training
    all_labels = [full_dataset.samples[i][1] for i in range(len(full_dataset))]
    class_weights = compute_class_weight('balanced', classes=np.unique(all_labels), y=all_labels)
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    print(f"📊 Class weights: {class_weights.cpu().numpy()}")
    
    # Loss function with class weights
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Differential learning rates: lower for Wav2Vec2, higher for classifier
    optimizer = optim.AdamW([
        {'params': model.wav2vec2.parameters(), 'lr': learning_rate * 0.1},  # Lower LR for pretrained
        {'params': model.attention_pooling.parameters(), 'lr': learning_rate},
        {'params': model.classifier.parameters(), 'lr': learning_rate}
    ], weight_decay=0.01)
    
    # Learning rate scheduler
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )
    
    # Training loop
    best_val_acc = 0.0
    model_save_dir = Path(EMOTION_MODEL_DIR)
    model_save_dir.mkdir(parents=True, exist_ok=True)
    
    # Start with Wav2Vec2 unfrozen from the beginning
    print("🔓 Training all layers from the start...")
    
    for epoch in range(epochs):
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_preds = []
        train_labels = []
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in pbar:
            # Skip empty batches (all samples failed to load)
            if batch is None:
                continue
                
            input_values = batch["input_values"].to(device)
            labels = batch["label"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            
            optimizer.zero_grad()
            logits = model(input_values, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()
            
            train_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            train_preds.extend(preds.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        train_acc = accuracy_score(train_labels, train_preds)
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                # Skip empty batches
                if batch is None:
                    continue
                    
                input_values = batch["input_values"].to(device)
                labels = batch["label"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                
                logits = model(input_values, attention_mask)
                loss = criterion(logits, labels)
                
                val_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
        
        val_acc = accuracy_score(val_labels, val_preds)
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"\n📊 Epoch {epoch+1}/{epochs}")
        print(f"   Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"   Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model_path = model_save_dir / "best_emotion_model.pt"
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'val_acc': val_acc,
                'emotion_map': EMOTION_MAP
            }, model_path)
            print(f"   ✅ Saved best model (Val Acc: {val_acc:.4f})")
    
    # Final evaluation
    print("\n" + "="*60)
    print("📊 TRAINING COMPLETE")
    print("="*60)
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(val_labels, val_preds)
    print("\nConfusion Matrix:")
    print(f"         {' '.join([f'{EMOTION_LABELS[i]:>4}' for i in range(len(EMOTION_LABELS))])}")
    for i, row in enumerate(cm):
        print(f"{EMOTION_LABELS[i]:>4}: {' '.join([f'{x:>4}' for x in row])}")
    
    # Classification report
    print("\n" + classification_report(val_labels, val_preds, target_names=EMOTION_LABELS))
    
    print(f"\n💾 Model saved to: {model_save_dir}")
    print("   Use this model by loading it in setup_models()")

def merge_discovered_to_known():
    """Merge discovered speakers into known speakers for retraining"""
    discovered_dir = Path(DISCOVERED_SPK_DIR)
    known_dir = Path(KNOWN_SPK_DIR)
    
    if not discovered_dir.exists():
        print("⚠️ No discovered speakers to merge")
        return
    
    # Find all speaker folders
    speaker_folders = [d for d in discovered_dir.iterdir() if d.is_dir()]
    
    if not speaker_folders:
        print("⚠️ No discovered speakers to merge")
        return
    
    print(f"🔄 Merging {len(speaker_folders)} discovered speakers into known speakers...")
    known_dir.mkdir(parents=True, exist_ok=True)
    
    for spk_folder in speaker_folders:
        # Get all audio files for this speaker
        audio_files = list(spk_folder.glob("*.wav"))
        
        if audio_files:
            # Use the first (best quality) sample
            src_audio = audio_files[0]
            dest_audio = known_dir / f"{spk_folder.name}.wav"
            
            # Copy to known_speakers
            import shutil
            shutil.copy2(src_audio, dest_audio)
            print(f"  ✓ {spk_folder.name} → {dest_audio}")
    
    print("✅ Merge complete! Run the script again to retrain with new speakers.")

# def identify_speaker(audio_crop, classifier, known_embeds, adapter=None, unknown_embeds=None, discovered_embeds=None, unknown_threshold=0.7):
#     """Compare current audio segment to the database"""
    
#     with torch.no_grad():
#         curr_emb = classifier.encode_batch(audio_crop.to(DEVICE))
#         # Apply adapter if available
#         if adapter is not None:
#             curr_emb = adapter(curr_emb)
    
#     best_score = 0.0
#     best_name = "Unknown"
    
#     # 1. Check against known speakers first
#     if known_embeds:
#         for name, ref_emb in known_embeds.items():
#             score = F.cosine_similarity(curr_emb, ref_emb, dim=-1).mean().item()
#             if score > best_score:
#                 best_score = score
#                 best_name = name
                
#         # Threshold: 0.25 is a good balance for ECAPA-TDNN
#         if best_score > 0.25:
#             return best_name, curr_emb
    
#     # 2. Check against previously discovered speakers
#     if discovered_embeds and len(discovered_embeds) > 0:
#         for spk_id, ref_emb in discovered_embeds.items():
#             if isinstance(ref_emb, torch.Tensor):
#                 ref_emb = ref_emb.to(curr_emb.device)
#                 score = F.cosine_similarity(curr_emb, ref_emb, dim=-1).mean().item()
#                 if score > unknown_threshold:
#                     return spk_id, curr_emb
    
#     # 3. Check against unknown speakers in current session
#     if unknown_embeds and len(unknown_embeds) > 0:
#         for unknown_id, unknown_emb in unknown_embeds.items():
#             score = F.cosine_similarity(curr_emb, unknown_emb, dim=-1).mean().item()
#             if score > unknown_threshold:
#                 return unknown_id, curr_emb
    
#     # This is a new unknown speaker
#     return "Unknown", curr_emb

def identify_speaker(
    audio_crop, 
    classifier, 
    known_embeds, 
    adapter=None, 
    unknown_embeds=None, 
    discovered_embeds=None, 
    unknown_threshold=0.7
):
    """Compare current audio segment to the database with debug score printing."""

    with torch.no_grad():
        curr_emb = classifier.encode_batch(audio_crop.to(DEVICE))
        if adapter is not None:
            curr_emb = adapter(curr_emb)

    all_scores = [] 

    # -------------------------
    # 1. Compare with known speakers
    # -------------------------
    best_score = 0.0
    best_name = "Unknown"

    if known_embeds:
        for name, ref_emb in known_embeds.items():
            score = F.cosine_similarity(curr_emb, ref_emb, dim=-1).mean().item()
            all_scores.append((name, score, "known"))

            if score > best_score:
                best_score = score
                best_name = name

        print("\n🔹 Known Speaker Scores:")
        for name, score, _ in sorted(all_scores, key=lambda x: x[1], reverse=True):
            print(f"   {name:20s}  score = {score:.4f}")

        if best_score > 0.5:
            print(f"👉 MATCHED known speaker: {best_name} (score={best_score:.4f})\n")
            return best_name, curr_emb

    # -------------------------
    # 2. Compare with discovered speakers (saved previously)
    # -------------------------
    discovered_scores = []

    if discovered_embeds:
        for spk_id, ref_emb in discovered_embeds.items():
            if isinstance(ref_emb, torch.Tensor):
                ref_emb = ref_emb.to(curr_emb.device)
            score = F.cosine_similarity(curr_emb, ref_emb, dim=-1).mean().item()
            discovered_scores.append((spk_id, score))
            all_scores.append((spk_id, score, "discovered"))

        print("\n🔹 Previously Discovered Speakers:")
        for name, score in sorted(discovered_scores, key=lambda x: x[1], reverse=True):
            print(f"   {name:20s}  score = {score:.4f}")

        for name, score in discovered_scores:
            if score > unknown_threshold:
                print(f"👉 MATCHED discovered speaker: {name} (score={score:.4f})\n")
                return name, curr_emb

    # -------------------------
    # 3. Compare with unknown speakers in current session
    # -------------------------
    session_unknown_scores = []

    if unknown_embeds:
        for unknown_id, unknown_emb in unknown_embeds.items():
            score = F.cosine_similarity(curr_emb, unknown_emb, dim=-1).mean().item()
            session_unknown_scores.append((unknown_id, score))
            all_scores.append((unknown_id, score, "session_unknown"))

        print("\n🔹 Session Unknown Speaker Scores:")
        for name, score in sorted(session_unknown_scores, key=lambda x: x[1], reverse=True):
            print(f"   {name:20s}  score = {score:.4f}")

        for name, score in session_unknown_scores:
            if score > unknown_threshold:
                print(f"👉 MATCHED session unknown speaker: {name} (score={score:.4f})\n")
                return name, curr_emb

    # -------------------------
    # NEW UNKNOWN SPEAKER
    # -------------------------
    print("\n⚠️  No match found → This is a NEW unknown speaker.")
    print("   All scores:")
    for name, score, group in sorted(all_scores, key=lambda x: x[1], reverse=True):
        print(f"   [{group}] {name:20s}  score={score:.4f}")

    return "Unknown", curr_emb


def process_single_file(file_path, models, known_embeds, output_path, adapter=None, discovered_embeds=None):
    # Unpack models
    if len(models) == 7:
        diar, spk_rec, asr, emo_pipeline, _, emotion_model, emotion_processor = models
    else:
        diar, spk_rec, asr, emo_pipeline = models[:4]
        emotion_model = None
        emotion_processor = None
    
    use_custom_emotion = emotion_model is not None
    
    waveform, sample_rate = torchaudio.load(file_path)
    
    # Run Diarization
    try:
        diarization = diar(file_path)
    except:
        return # Skip failed files

    results = []
    local_speaker_map = {} # Optimization: Don't re-check the same speaker 50 times in one file
    unknown_embeds = {}  # Store embeddings for unknown speakers in this file
    unknown_counter = 1  # Counter for unknown speaker IDs
    newly_discovered = []  # Track speakers we need to save

    for turn, _, local_spk in diarization.itertracks(yield_label=True):
        if (turn.end - turn.start) < 0.5: continue # Skip short noise

        # Crop Audio
        start_sample = int(turn.start * sample_rate)
        end_sample = int(turn.end * sample_rate)
        crop = waveform[:, start_sample:end_sample]
        
        # 1. IDENTIFY SPEAKER
        if local_spk not in local_speaker_map:
            # Check our database (known + discovered + current session unknowns)
            real_name, curr_emb = identify_speaker(
                crop, spk_rec, known_embeds, adapter, unknown_embeds, discovered_embeds
            )
            
            if real_name != "Unknown":
                local_speaker_map[local_spk] = real_name
            else:
                # Create a new unknown speaker ID
                unknown_id = f"Unknown_Speaker_{unknown_counter}"
                unknown_counter += 1
                local_speaker_map[local_spk] = unknown_id
                
                # Store embedding for this unknown speaker
                if curr_emb is not None:
                    unknown_embeds[unknown_id] = curr_emb
                    # Save this speaker (audio + embedding) to disk
                    newly_discovered.append((unknown_id, curr_emb, crop, sample_rate))
        
        final_name = local_speaker_map[local_spk]

        # 2. ASR & Emotion
        try:
            text = asr({"raw": crop[0].numpy(), "sampling_rate": sample_rate})["text"]
        except:
            text = ""
        
        # Emotion detection
        try:
            if use_custom_emotion:
                top_emo, score = predict_emotion_custom(crop, sample_rate, emotion_model, emotion_processor)
            else:
                emo = emo_pipeline({"raw": crop[0].numpy(), "sampling_rate": sample_rate})
                top_emo = emo[0]["label"]
                score = emo[0]["score"]
        except:
            top_emo = "unknown"
            score = 0.0

        results.append({
            "speaker": final_name, 
            "start": round(turn.start, 2),
            "end": round(turn.end, 2),
            "text": text,
            "emotion": top_emo,
            "emotion_conf": round(score, 2)
        })

    # Save discovered speakers to disk
    for unknown_id, emb, audio_crop, sr in newly_discovered:
        save_discovered_speaker(unknown_id, emb, audio_crop, sr)

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    # Memory Cleanup
    del waveform, diarization, results
    gc.collect()
    torch.cuda.empty_cache()

def main():
    # Display mode selection menu
    print("\n" + "="*60)
    print("🎙️  SPEAKER RECOGNITION SYSTEM")
    print("="*60)
    print("\nChoose mode:")
    print("  1. Batch Processing (process all files in output_audio/)")
    print("  2. Interactive Mode (manual audio input)")
    print("  3. Train Emotion Model (train custom emotion recognition)\n")
    
    mode = input("Enter choice (1/2/3): ").strip()
    
    if mode == "2":
        # Run interactive mode
        interactive_mode()
        return
    
    elif mode == "3":
        # Train emotion model
        print("\n" + "="*60)
        print("🎭 EMOTION MODEL TRAINING")
        print("="*60)
        train_emotion_model()
        return
    
    elif mode != "1":
        print("⚠️ Invalid choice. Defaulting to Batch Processing mode.")
    
    # === BATCH PROCESSING MODE (Original functionality) ===
    print("\n" + "="*60)
    print("📦 BATCH PROCESSING MODE")
    print("="*60)
    
    # 0. Check if user wants to merge discovered speakers into known speakers
    discovered_dir = Path(DISCOVERED_SPK_DIR)
    if discovered_dir.exists() and any(discovered_dir.iterdir()):
        merge_input = input("\n🔍 Found discovered speakers. Merge them into known speakers and retrain? (y/n): ").strip().lower()
        if merge_input == 'y':
            merge_discovered_to_known()
            # Force retraining after merge
            if os.path.exists(os.path.join(FINETUNED_MODEL_DIR, "adapter.pt")):
                os.remove(os.path.join(FINETUNED_MODEL_DIR, "adapter.pt"))
            print("🔄 Model will be retrained with new speakers...")
    
    # 1. Check if we need to fine-tune the model
    if not os.path.exists(os.path.join(FINETUNED_MODEL_DIR, "adapter.pt")):
        print("🔧 Fine-tuned model not found. Starting fine-tuning process...")
        finetune_speaker_model(KNOWN_SPK_DIR, FINETUNED_MODEL_DIR, epochs=10)
    else:
        print("✅ Fine-tuned model already exists. Skipping training.")
        user_input = input("Do you want to retrain the model? (y/n): ").strip().lower()
        if user_input == 'y':
            print("🔄 Retraining model...")
            finetune_speaker_model(KNOWN_SPK_DIR, FINETUNED_MODEL_DIR, epochs=10)
    
    # 2. Setup - Load models with custom emotion model
    models = setup_models(use_finetuned=True, use_custom_emotion=True)
    adapter = models[4] if len(models) > 4 else None
    
    # 3. Load Fingerprints
    known_embeds = load_known_speakers(models[1], KNOWN_SPK_DIR, adapter)
    
    # 4. Load previously discovered speakers
    discovered_embeds = load_discovered_speakers()
    
    # 5. Find Chunks
    all_files = list(Path(INPUT_CHUNKS_DIR).rglob("*.wav"))
    print(f"▶️ Processing {len(all_files)} chunks...")
    
    # 6. Loop
    for file_path in tqdm(all_files):
        try:
            # Create mirror output path
            relative_path = file_path.relative_to(Path(INPUT_CHUNKS_DIR))
            output_json = Path(OUTPUT_DIR) / relative_path.with_suffix(".json")
            
            if output_json.exists(): continue
            
            process_single_file(str(file_path), models, known_embeds, output_json, adapter, discovered_embeds)
            
        except Exception as e:
            print(f"Error processing {file_path.name}: {e}")
    
    print("\n" + "="*60)
    print("✅ Processing complete!")
    print(f"📊 Results saved to: {OUTPUT_DIR}")
    
    # Summary of discovered speakers
    final_discovered = load_discovered_speakers()
    if final_discovered:
        print(f"🔍 Discovered {len(final_discovered)} unique unknown speakers")
        print(f"📁 Audio samples saved to: {DISCOVERED_SPK_DIR}")
        print("\n💡 Tip: Run again and choose 'y' to merge discovered speakers into known speakers for better recognition!")
    print("="*60)

if __name__ == "__main__":
    main()