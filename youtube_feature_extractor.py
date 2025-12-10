from pathlib import Path
from typing import Dict, Any, List
import re

import numpy as np
from textblob import TextBlob
import yt_dlp
import joblib
import tensorflow as tf

# ==============================
# CONFIG – paths and model load
# ==============================
BASE_DIR = Path(__file__).resolve().parent
# We start with the TEXT CNN model
TEXT_MODEL_DIR = BASE_DIR / "models" / "text"

print(f"🔎 Loading text CNN model from: {TEXT_MODEL_DIR}")

TEXT_MODEL = tf.keras.models.load_model(TEXT_MODEL_DIR / "cnn_best.h5")
TEXT_IMPUTER = joblib.load(TEXT_MODEL_DIR / "imputer.joblib")
TEXT_SCALER = joblib.load(TEXT_MODEL_DIR / "scaler.joblib")
TEXT_FEATURE_COLS: List[str] = joblib.load(TEXT_MODEL_DIR / "feature_columns.joblib")
TEXT_CLASS_LABELS_RAW = joblib.load(TEXT_MODEL_DIR / "class_labels.joblib")

# convert np.int64 etc. to plain int
TEXT_CLASS_LABELS = [int(c) for c in TEXT_CLASS_LABELS_RAW]

# We know classes are 0,1,2 = Low/Medium/High
LEVEL_NAMES = {0: "Low", 1: "Medium", 2: "High"}


# ==============================
# Helpers to get YT info
# ==============================
def get_video_info(url: str) -> Dict[str, Any]:
    """
    Fetch metadata from a YouTube URL using yt_dlp (no download).
    """
    ydl_opts = {
        "quiet": True,
        "skip_download": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
    return info


def count_hashtags(text: str) -> int:
    """
    Count #hashtags in title + description.
    """
    return len(re.findall(r"#\w+", text or ""))


def get_sentiment(text: str) -> float:
    """
    Return polarity score from -1 to 1 using TextBlob sentiment.
    """
    if not text:
        return 0.0
    return float(TextBlob(text).sentiment.polarity)


# ==============================
# Build FEATURES for TEXT model
# ==============================
def build_text_features_from_info(info: Dict[str, Any]) -> Dict[str, float]:
    """
    Build a dict with keys exactly matching TEXT_FEATURE_COLS
    for the TEXT CNN.

    From inspection, your text model uses:
      - duration_seconds
      - hashtag_count
      - title_sentiment
    """
    title = info.get("title") or ""
    description = info.get("description") or ""
    duration = info.get("duration") or 0  # in seconds

    features = {
        "duration_seconds": float(duration),
        "hashtag_count": float(count_hashtags(title + " " + description)),
        "title_sentiment": float(get_sentiment(title)),
    }

    return features


# ==============================
# Prediction helpers
# ==============================
def predict_engagement_from_features(feature_dict: Dict[str, float]) -> Dict[str, Any]:
    """
    Take a feature dict, order it as TEXT_FEATURE_COLS, run
    imputer+scaler+CNN, and return predicted class + probabilities.
    """
    # order features exactly as during training
    row = [feature_dict.get(col, np.nan) for col in TEXT_FEATURE_COLS]
    X = np.array([row], dtype="float32")  # shape (1, n_features)

    # impute + scale
    X_imp = TEXT_IMPUTER.transform(X)
    X_scaled = TEXT_SCALER.transform(X_imp)

    # CNN expects (samples, features, channels)
    X_cnn = np.expand_dims(X_scaled, axis=-1)

    proba = TEXT_MODEL.predict(X_cnn, verbose=0)[0]  # shape (n_classes,)
    pred_idx = int(np.argmax(proba))

    # TEXT_CLASS_LABELS is e.g. [0,1,2]
    pred_class = int(TEXT_CLASS_LABELS[pred_idx])
    pred_label_name = LEVEL_NAMES.get(pred_class, str(pred_class))

    return {
        "predicted_class": pred_class,
        "predicted_label_name": pred_label_name,
        "probabilities": proba.tolist(),
    }


def analyze_youtube_url(url: str) -> Dict[str, Any]:
    """
    Full pipeline: URL -> metadata -> features -> prediction.
    Uses ONLY the text model for now.
    """
    info = get_video_info(url)
    feats = build_text_features_from_info(info)
    pred = predict_engagement_from_features(feats)

    return {
        "video_id": info.get("id"),
        "title": info.get("title"),
        "channel": info.get("uploader"),
        "features_used": TEXT_FEATURE_COLS,
        "raw_features": feats,
        **pred,
    }
