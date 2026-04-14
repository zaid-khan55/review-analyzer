import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# columns in the order i want them in the csv
COL_ORDER = [
    "author", "rating", "date", "title",
    "text_original", "text_cleaned", "chunks",
    "sentiment", "sentiment_score", "summary", "error", "url",
]


def build_dataframe(records):
    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)

    # reorder columns - put the important stuff first
    existing = [c for c in COL_ORDER if c in df.columns]
    rest = [c for c in df.columns if c not in COL_ORDER]
    return df[existing + rest]


def save_results(records, output_dir="output", prefix="reviews"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out / f"{prefix}_{ts}.csv"
    json_path = out / f"{prefix}_{ts}.json"

    df = build_dataframe(records)

    # utf-8-sig adds BOM so excel opens it correctly on windows
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    logger.info(f"saved csv: {csv_path}")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2, default=str)
    logger.info(f"saved json: {json_path}")

    return {"csv": str(csv_path), "json": str(json_path)}


def print_summary(records):
    if not records:
        print("no results to show")
        return

    print(f"\n{'=' * 60}")
    print(f"  results: {len(records)} review(s) processed")
    print(f"{'=' * 60}")

    for i, rec in enumerate(records, 1):
        print(f"\n  [{i}] {rec.get('title', 'N/A')}")
        print(f"      author   : {rec.get('author', 'N/A')}")
        print(f"      rating   : {rec.get('rating', 'N/A')}")
        print(f"      sentiment: {rec.get('sentiment', 'N/A')} (score: {rec.get('sentiment_score', 'N/A')})")
        print(f"      summary  : {rec.get('summary', 'N/A')}")
        if rec.get("error"):
            print(f"      ERROR: {rec['error']}")

    print(f"\n{'=' * 60}\n")
