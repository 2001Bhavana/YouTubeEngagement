from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from youtube_feature_extractor import analyze_youtube_url

app = FastAPI(title="YouTube Engagement CNN API")

# Allow browser-based frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # later you can restrict to specific domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictLinkRequest(BaseModel):
    video_url: str


@app.get("/")
def root():
    return {
        "message": "YouTube Engagement CNN API is running.",
        "usage": "POST /predict_link with JSON { 'video_url': 'https://youtu.be/...' }",
    }


@app.post("/predict_link")
def predict_link(req: PredictLinkRequest):
    """
    Accepts a YouTube URL, extracts features, runs the TEXT CNN,
    and returns the predicted engagement level.
    """
    try:
        result = analyze_youtube_url(req.video_url)
        return {
            "status": "ok",
            **result,
        }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
        }


# Optional: run with `python cnn_api.py`
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("cnn_api:app", host="0.0.0.0", port=8000, reload=True)
