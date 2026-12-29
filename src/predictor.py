"""Load and run the saved LSTM model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.preprocessing import clean_text


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "complaint_lstm.keras"
CLASSES_PATH = ROOT / "models" / "class_names.json"


def load_artifacts() -> tuple[keras.Model, list[str]]:
    """Load the model and its notebook-ordered class names."""
    if not MODEL_PATH.is_file() or not CLASSES_PATH.is_file():
        raise FileNotFoundError(
            "The trained model is missing. Run `python train_model.py` first."
        )
    model = keras.models.load_model(MODEL_PATH)
    class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    if len(class_names) != model.output_shape[-1]:
        raise ValueError("Saved class names do not match the model output size")
    return model, class_names


def predict_complaint(
    model: keras.Model, class_names: list[str], raw_text: str
) -> dict:
    """Return the highest scoring category and all model probabilities."""
    cleaned = clean_text(raw_text)
    if len(cleaned.split()) < 2:
        raise ValueError("Please enter at least two words describing the complaint.")
    probabilities = np.asarray(
        model.predict(tf.constant([[cleaned]]), verbose=0)[0], dtype=float
    )
    best_index = int(probabilities.argmax())
    return {
        "cleaned_text": cleaned,
        "category": class_names[best_index],
        "confidence": float(probabilities[best_index]),
        "probabilities": {
            class_names[index]: float(probability)
            for index, probability in enumerate(probabilities)
        },
    }
