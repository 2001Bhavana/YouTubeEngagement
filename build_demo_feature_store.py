# build_demo_feature_store.py

from pathlib import Path
import json
from typing import Dict, Any, List

from youtube_feature_extractor import get_video_info, build_text_features_from_info

# ==============================
# CONFIG
# ==============================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

OUT_PATH = DATA_DIR / "demo_videos_features.json"

# ⬅️ Use **your own** makeup tutorial links (from your dataset)
DEMO_URLS: List[str] = [
    "https://www.youtube.com/watch?v=7BaqKJ3tuHY",
    "https://www.youtube.com/watch?v=MVT4JJrYDpE",
     "https://www.youtube.com/watch?v=XDEnnYwbx_w"
]


def main():
    records = []

    for url in DEMO_URLS:
        print(f"\n📹 Extracting features for: {url}")
        try:
            # 1) Get full YouTube metadata using yt_dlp
            info: Dict[str, Any] = get_video_info(url)

        except Exception as e:
            print(f"❌ Skipping {url}: could not fetch info with yt_dlp.")
            print(f"   Reason: {e}")
            continue

        try:
            # 2) Build TEXT features the model expects
            feats: Dict[str, float] = build_text_features_from_info(info)
        except Exception as e:
            print(f"❌ Skipping {url}: error while building features.")
            print(f"   Reason: {e}")
            continue

        video_id = info.get("id")

        record = {
            "video_id": video_id,
            "video_url": url,
            "title": info.get("title"),
            "channel": info.get("uploader"),
            # ✅ features for your text CNN
            "duration_seconds": float(feats["duration_seconds"]),
            "hashtag_count": float(feats["hashtag_count"]),
            "title_sentiment": float(feats["title_sentiment"]),
        }

        print(f"✅ OK: {video_id} – {record['title']}")
        records.append(record)

    if not records:
        print("\n⚠ No records were successfully processed. "
              "Check your DEMO_URLS or your network/yt-dlp setup.")
    else:
        OUT_PATH.write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"\n🎉 Saved {len(records)} demo records to: {OUT_PATH.resolve()}")


if __name__ == "__main__":
    main()

