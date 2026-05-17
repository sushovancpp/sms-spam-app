"""
FastAPI backend for SMS Spam Detection
Serves predictions from all three trained models.

Run with:
    uvicorn api:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Literal
import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
import time
import os

# ── App Setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="SMS Spam Detection API",
    description="Classifies SMS messages as spam or ham using three deep-learning models.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model Registry ────────────────────────────────────────────────────────────

MODEL_PATHS = {
    "dense":  "spam_dense.keras",
    "use":    "spam_use_model.keras",
}

MODEL_LABELS = {
    "dense": "Dense Embedding",
    "use":   "Transfer Learning (USE)",
}

_model_cache: dict = {}

# Recreate use_layer exactly as it was defined in the training notebook.
# The saved USE model has a Lambda layer that closes over this variable,
# so it must exist in the global scope when the model is loaded.
use_layer = hub.KerasLayer(
    "https://tfhub.dev/google/universal-sentence-encoder/4",
    trainable=False,
    input_shape=[],
    dtype=tf.string,
    name="USE",
)

CUSTOM_OBJECTS = {"KerasLayer": hub.KerasLayer}


def get_model(name: str):
    """Lazy-load and cache models."""
    if name not in _model_cache:
        path = MODEL_PATHS.get(name)
        if path is None or not os.path.exists(path):
            raise HTTPException(
                status_code=404,
                detail=f"Model '{name}' not found. Make sure '{path}' is in the working directory.",
            )
        _model_cache[name] = tf.keras.models.load_model(
            path,
            custom_objects=CUSTOM_OBJECTS,
            safe_mode=False,
        )
    return _model_cache[name]


# ── Schemas ───────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000, example="Congratulations! You've won a free iPhone. Click here to claim.")
    model: Literal["dense", "use"] = Field(default="use", description="Which model to use for prediction")


class PredictResponse(BaseModel):
    message: str
    model_used: str
    label: Literal["spam", "ham"]
    confidence: float = Field(..., description="Probability of being SPAM (0.0 – 1.0)")
    confidence_pct: str
    inference_ms: float


class BulkPredictRequest(BaseModel):
    messages: list[str] = Field(..., min_length=1, max_length=100)
    model: Literal["dense", "use"] = Field(default="use")


class BulkPredictResponse(BaseModel):
    model_used: str
    total: int
    spam_count: int
    ham_count: int
    results: list[dict]


class HealthResponse(BaseModel):
    status: str
    loaded_models: list[str]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", tags=["Info"])
def root():
    return {
        "message": "SMS Spam Detection API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"])
def health():
    return HealthResponse(
        status="ok",
        loaded_models=list(_model_cache.keys()),
    )


@app.get("/models", tags=["Info"])
def list_models():
    """List available models and their descriptions."""
    return {
        "models": [
            {
                "id": "dense",
                "name": "Dense Embedding",
                "description": "TextVectorization + Embedding + Dense layers. Fast and lightweight.",
                "accuracy": 0.9794,
                "f1_score": 0.919,
            },
            {
                "id": "use",
                "name": "Transfer Learning (USE)",
                "description": "Google Universal Sentence Encoder. Best overall performance.",
                "accuracy": 0.9857,
                "f1_score": 0.945,
            },
        ]
    }


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict(req: PredictRequest):
    """
    Classify a single SMS message as spam or ham.

    - **message**: The SMS text to classify
    - **model**: `dense` (fast) or `use` (most accurate, default)
    """
    model = get_model(req.model)

    t0 = time.perf_counter()
    raw = model.predict(tf.constant([req.message]), verbose=0)[0][0]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    confidence = float(raw)
    label = "spam" if confidence >= 0.5 else "ham"

    # Confidence towards the predicted class (not always towards spam)
    display_conf = confidence if label == "spam" else 1.0 - confidence

    return PredictResponse(
        message=req.message,
        model_used=MODEL_LABELS[req.model],
        label=label,
        confidence=round(display_conf, 4),
        confidence_pct=f"{display_conf * 100:.1f}%",
        inference_ms=round(elapsed_ms, 2),
    )


@app.post("/predict/bulk", response_model=BulkPredictResponse, tags=["Prediction"])
def predict_bulk(req: BulkPredictRequest):
    """
    Classify up to 100 SMS messages in one call.
    Returns per-message results plus aggregate counts.
    """
    model = get_model(req.model)

    inputs = tf.constant(req.messages)
    preds = model.predict(inputs, verbose=0).flatten()

    results = []
    for msg, raw in zip(req.messages, preds):
        conf = float(raw)
        label = "spam" if conf >= 0.5 else "ham"
        display_conf = conf if label == "spam" else 1.0 - conf
        results.append({
            "message": msg,
            "label": label,
            "confidence": round(display_conf, 4),
            "confidence_pct": f"{display_conf * 100:.1f}%",
        })

    spam_count = sum(1 for r in results if r["label"] == "spam")

    return BulkPredictResponse(
        model_used=MODEL_LABELS[req.model],
        total=len(results),
        spam_count=spam_count,
        ham_count=len(results) - spam_count,
        results=results,
    )