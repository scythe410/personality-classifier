"""FastAPI inference service for the personality classifier.

Loads the serialized sklearn pipeline (all preprocessing lives inside it) and its
metadata once at startup, then serves raw records at POST /predict.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI

from app.schema import PersonalityFeatures, PredictionResponse

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

print(f"[INFO] loading model artifact and metadata from {MODELS_DIR}")
# Trusted first-party artifact: pipeline.joblib is produced by our own training
# notebook and shipped in this repo, not loaded from any untrusted source.
pipeline = joblib.load(MODELS_DIR / "pipeline.joblib")
with open(MODELS_DIR / "metadata.json") as f:
    metadata = json.load(f)

FEATURE_ORDER = metadata["feature_order"]
NUMERIC_FEATURES = metadata["numeric_features"]
# The two Yes/No flags are the model's dominant feature, but the fitted encoder
# uses handle_unknown="ignore": a casing/whitespace variant ("yes", " Yes ")
# would encode as all-zeros and silently route as "not Yes", flipping the
# prediction with no error. Canonicalize these at the API boundary.
BINARY_FEATURES = [name for name in FEATURE_ORDER if name not in NUMERIC_FEATURES]
POSITIVE_CLASS = metadata["positive_class"]
CLASSES = list(pipeline.classes_)
# resolve the positive-class column by label, not position, so the probability
# stays correct even if sklearn ever reorders classes_
POS_INDEX = CLASSES.index(POSITIVE_CLASS)
print(f"[SUCCESS] model ready: {metadata['model']} | classes {CLASSES} | positive={POSITIVE_CLASS}")

app = FastAPI(
    title="Personality Classifier",
    description="Predict Introvert vs Extrovert from a raw survey record.",
    version="1.0.0",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": metadata["model"], "classes": CLASSES}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: PersonalityFeatures) -> PredictionResponse:
    # Rebuild a single-row DataFrame in the exact feature order the pipeline saw
    # at fit time; the pipeline's imputer handles any nulls.
    row = {name: getattr(features, name) for name in FEATURE_ORDER}
    # Canonicalize Yes/No flags so casing/whitespace variants ("yes", " Yes ")
    # match the "Yes"/"No" categories the encoder was fit on; leave None for the
    # imputer.
    for name in BINARY_FEATURES:
        value = row[name]
        if isinstance(value, str):
            row[name] = value.strip().title()
    frame = pd.DataFrame([row], columns=FEATURE_ORDER)
    # Ensure numeric columns are float (a lone None would otherwise be object),
    # and normalize missing markers to NaN for the imputers.
    frame[NUMERIC_FEATURES] = frame[NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce")
    frame = frame.where(pd.notna(frame), np.nan)

    personality = str(pipeline.predict(frame)[0])
    probability_introvert = float(pipeline.predict_proba(frame)[0, POS_INDEX])
    return PredictionResponse(
        personality=personality,
        probability_introvert=probability_introvert,
    )
