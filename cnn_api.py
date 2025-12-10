from pathlib import Path
import json
from typing import Dict, Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

#Use the prediction helper from your extractor (no yt_dlp here)
from youtube_feature_extractor import predict_engagement_from_features

app = FastAPI(title="YouTube Engagement CNN API")

# Allow browser-based frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # later you can restrict to specific domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==============================
# Load demo feature store
# ==============================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FEATURE_STORE_PATH = DATA_DIR / "demo_videos_features.json"

if not FEATURE_STORE_PATH.exists():
    raise RuntimeError(f"Feature store not found at {FEATURE_STORE_PATH}")

with FEATURE_STORE_PATH.open("r", encoding="utf-8") as f:
    _records = json.load(f)

# Map: video_id -> record
FEATURES_BY_ID: Dict[str, Dict[str, Any]] = {row["video_id"]: row for row in _records}


class PredictLinkRequest(BaseModel):
    video_url: str


# ==============================
# Helper functions
# ==============================

def extract_video_id(url: str) -> str:
    """
    Extracts the video ID from full youtube.com or youtu.be URLs.
    """
    import re

    # youtu.be/VIDEOID
    m = re.search(r"youtu\\.be/([A-Za-z0-9_-]{6,})", url)
    if m:
        return m.group(1)

    # youtube.com/watch?v=VIDEOID
    m = re.search(r"v=([A-Za-z0-9_-]{6,})", url)
    if m:
        return m.group(1)

    # fallback: last path segment
    return url.rstrip("/").split("/")[-1]


def build_feature_dict_from_row(row: Dict[str, Any]) -> Dict[str, float]:
    """
    Convert one JSON row into the feature dict expected by
    predict_engagement_from_features().
    """
    return {
        "duration_seconds": float(row["duration_seconds"]),
        "hashtag_count": float(row["hashtag_count"]),
        "title_sentiment": float(row["title_sentiment"]),
    }


# ==============================
# Routes
# ==============================

@app.get("/")
def root():
    return {
        "message": "YouTube Engagement CNN API is running.",
        "usage": "POST /predict_link with JSON { 'video_url': 'https://youtu.be/...' }",
        "mode": "offline_demo",
    }


@app.post("/predict_link")
def predict_link(req: PredictLinkRequest):
    """
    Offline demo mode:
    - Extract video_id from the URL
    - Look up precomputed features in demo_videos_features.json
    - Run the TEXT CNN and return the predicted engagement level
    """
    try:
        video_id = extract_video_id(req.video_url)

        if video_id not in FEATURES_BY_ID:
            return {
                "status": "error",
                "message": (
                    "This demo API only supports a curated set of videos used "
                    "in our project dataset. Please use one of the makeup "
                    "tutorial links included in the demo."
                ),
            }

        row = FEATURES_BY_ID[video_id]
        feature_dict = build_feature_dict_from_row(row)

        # ✅ Call your existing prediction helper
        pred = predict_engagement_from_features(feature_dict)

        return {
            "status": "ok",
            "mode": "offline_demo",
            "video_id": video_id,
            "video_url": row.get("video_url"),
            "title": row.get("title"),
            "channel": row.get("channel"),
            "features_used": list(feature_dict.keys()),
            "raw_features": feature_dict,
            **pred,
        }

    except Exception as e:
        # Keep the old pattern: 200 OK with status="error"
        return {
            "status": "error",
            "message": str(e),
        }


# Optional: run with `python cnn_api.py`
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("cnn_api:app", host="0.0.0.0", port=8000, reload=True)
