import os
import shutil
import tempfile
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from pipeline import (
    setup_models,
    load_known_speakers,
    load_discovered_speakers,
    process_single_file,
    analyze_single_audio,
    finetune_speaker_model,
    train_emotion_model,
    merge_discovered_to_known,
    INPUT_CHUNKS_DIR,
    KNOWN_SPK_DIR,
    OUTPUT_DIR,
    DISCOVERED_SPK_DIR,
)


app = FastAPI(
    title="ML Final Project Audio API",
    description="FastAPI wrapper for Batch Processing, Interactive Mode, and Emotion Model Training.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



MODELS = None          
KNOWN_EMBEDS = None    
DISCOVERED_EMBEDS = None  
ADAPTER = None


def ensure_directories():
    os.makedirs(INPUT_CHUNKS_DIR, exist_ok=True)
    os.makedirs(KNOWN_SPK_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DISCOVERED_SPK_DIR, exist_ok=True)


def load_all_models(force_reload: bool = False):
    global MODELS, KNOWN_EMBEDS, DISCOVERED_EMBEDS, ADAPTER

    if MODELS is None or force_reload:
        MODELS = setup_models(
            use_finetuned=True,
            use_custom_emotion=True
        )
        ADAPTER = MODELS[4]

    if KNOWN_EMBEDS is None or force_reload:
        KNOWN_EMBEDS = load_known_speakers(
            MODELS[1],  # spk_classifier
            KNOWN_SPK_DIR,
            adapter=ADAPTER,
        )

    if DISCOVERED_EMBEDS is None or force_reload:
        DISCOVERED_EMBEDS = load_discovered_speakers()

    return MODELS, KNOWN_EMBEDS, DISCOVERED_EMBEDS, ADAPTER


# -----------------------------
# Pydantic models for responses
# -----------------------------

class SegmentResult(BaseModel):
    speaker: str
    start: float
    end: float
    text: str
    emotion: Optional[str] = None
    emotion_conf: Optional[float] = None


class BatchProcessResponse(BaseModel):
    processed_files: List[str]
    output_json_paths: List[str]


class AddSpeakerResponse(BaseModel):
    speaker_name: str
    saved_file_path: str
    retrained: bool


class AnalyzeResponse(BaseModel):
    segments: List[SegmentResult]


class TrainEmotionResponse(BaseModel):
    message: str




@app.get("/")
def read_root():
    return {
        "message": "ML Final Project Audio API",
        "modes": {
            "mode_1_batch_processing": "POST /mode1/batch-process",
            "mode_2_add_speaker": "POST /mode2/add-speaker",
            "mode_2_analyze_single": "POST /mode2/analyze-single",
            "mode_3_train_emotion": "POST /mode3/train-emotion",
        },
    }


# -----------------------------
# Mode 1: Batch Processing
# -----------------------------

@app.post("/mode1/batch-process", response_model=BatchProcessResponse)
def mode1_batch_process(
    merge_discovered: bool = Form(False),
    force_reload_models: bool = Form(False),
):

    ensure_directories()

    if merge_discovered:
        merge_discovered_to_known()

    models, known_embeds, discovered_embeds, adapter = load_all_models(
        force_reload=force_reload_models
    )

    diarization, spk_classifier, asr, emo_pipeline, _, emotion_model, emotion_processor = models

    processed_files = []
    output_json_paths = []


    for root, _, files in os.walk(INPUT_CHUNKS_DIR):
        for f in files:
            if not f.lower().endswith(".wav"):
                continue

            in_path = os.path.join(root, f)


            rel_path = os.path.relpath(in_path, INPUT_CHUNKS_DIR)
            base_name = os.path.splitext(rel_path)[0]
            out_json_path = os.path.join(OUTPUT_DIR, base_name + ".json")
            os.makedirs(os.path.dirname(out_json_path), exist_ok=True)

            process_single_file(
                file_path=in_path,
                models=models,
                known_embeds=known_embeds,
                output_path=out_json_path,
                adapter=adapter,
                discovered_embeds=discovered_embeds,
            )

            processed_files.append(in_path)
            output_json_paths.append(out_json_path)

    return BatchProcessResponse(
        processed_files=processed_files,
        output_json_paths=output_json_paths,
    )


# -----------------------------
# Mode 2: Interactive - Add Speaker
# -----------------------------

@app.post("/mode2/add-speaker", response_model=AddSpeakerResponse)
async def mode2_add_speaker(
    speaker_name: str = Form(...),
    audio: UploadFile = File(...),
    retrain_speaker_model: bool = Form(False),
):

    ensure_directories()

    spk_dir = os.path.join(KNOWN_SPK_DIR, speaker_name)
    os.makedirs(spk_dir, exist_ok=True)

    ext = os.path.splitext(audio.filename)[1]
    save_name = f"{speaker_name}_{audio.filename}"
    save_path = os.path.join(spk_dir, save_name)

    with open(save_path, "wb") as f:
        data = await audio.read()
        f.write(data)

    retrained = False
    if retrain_speaker_model:
        finetune_speaker_model(
            known_dir=KNOWN_SPK_DIR,
            save_dir=os.path.dirname(__file__), 
            epochs=10,
            batch_size=4,
            learning_rate=1e-4,
        )
        load_all_models(force_reload=True)
        retrained = True

    return AddSpeakerResponse(
        speaker_name=speaker_name,
        saved_file_path=save_path,
        retrained=retrained,
    )


# -----------------------------
# Mode 2: Interactive - Analyze Single Audio
# -----------------------------

@app.post("/mode2/analyze-single", response_model=AnalyzeResponse)
async def mode2_analyze_single(
    audio: UploadFile = File(...),
    save_unknown: bool = Form(True),
    force_reload_models: bool = Form(False),
):

    ensure_directories()

    models, known_embeds, discovered_embeds, adapter = load_all_models(
        force_reload=force_reload_models
    )

    suffix = os.path.splitext(audio.filename)[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_data = await audio.read()
        tmp.write(tmp_data)
        tmp_path = tmp.name

    try:
        results = analyze_single_audio(
            audio_path=tmp_path,
            models=models,
            known_embeds=known_embeds,
            adapter=adapter,
            discovered_embeds=discovered_embeds,
            save_unknown=save_unknown,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    segments = [
        SegmentResult(
            speaker=seg.get("speaker", "Unknown"),
            start=float(seg.get("start", 0.0)),
            end=float(seg.get("end", 0.0)),
            text=seg.get("text", ""),
            emotion=seg.get("emotion"),
            emotion_conf=float(seg.get("emotion_conf", 0.0)) if seg.get("emotion_conf") is not None else None,
        )
        for seg in results
    ]

    return AnalyzeResponse(segments=segments)


# -----------------------------
# Mode 3: Train Emotion Model
# -----------------------------

@app.post("/mode3/train-emotion", response_model=TrainEmotionResponse)
def mode3_train_emotion(
    epochs: int = Form(20),
    batch_size: int = Form(8),
    learning_rate: float = Form(5e-5),
):

    try:
        train_emotion_model(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
        )

        load_all_models(force_reload=True)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return TrainEmotionResponse(
        message=f"Emotion model training finished. epochs={epochs}, batch_size={batch_size}, lr={learning_rate}"
    )



if __name__ == "__main__":
    import uvicorn

    ensure_directories()
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
