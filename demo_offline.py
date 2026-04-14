# offline demo - runs the full pipeline without any network or api key
# useful for showing how the app works in the video without exposing credentials
#
# usage: python demo_offline.py

import sys
import json
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.preprocessor import preprocess_review
from src.storage import save_results, print_summary

logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)

# sample reviews i'm using to demo the pipeline
# based on realistic amazon-style reviews for a book
SAMPLE_REVIEWS = [
    {
        "author": "Sarah M.",
        "rating": 5,
        "date": "January 12, 2024",
        "title": "Absolutely love this book!",
        "text": "I wasn't sure what to expect when I picked this up, but wow it completely blew me away. "
                "The writing is vivid, the characters feel real, and I found myself staying up way past "
                "midnight just to finish one more chapter. The plot twists were genuinely surprising, "
                "which is rare these days. I've already recommended it to three friends.",
        "verified": True,
        "url": "http://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html",
    },
    {
        "author": "John D.",
        "rating": 2,
        "date": "February 3, 2024",
        "title": "Didn't match the hype",
        "text": "I'd heard so much about this book but honestly found it quite tedious. The first half "
                "is incredibly slow, and the main character is hard to root for. I pushed through hoping "
                "it would get better but the ending felt rushed and left a lot of threads unresolved. "
                "The prose is fine but nothing special. Wouldn't recommend.",
        "verified": True,
        "url": "http://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html",
    },
    {
        "author": "PriyaR",
        "rating": 4,
        "date": "March 20, 2024",
        "title": "Great read, minor issues",
        "text": "Really enjoyed this. The world-building is fantastic and the dialogue is witty. "
                "My only complaint is that the middle section drags a bit - a tighter edit would help. "
                "The final act more than makes up for it though. Four solid stars.",
        "verified": False,
        "url": "http://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html",
    },
]

# hardcoded "llm responses" so we can demo without an api key
MOCK_LLM_RESULTS = [
    {
        "sentiment": "positive",
        "score": 5,
        "summary": "Very enthusiastic review praising the writing and plot twists. Reviewer stayed up late to finish and has already recommended it to friends.",
        "error": None,
    },
    {
        "sentiment": "negative",
        "score": 2,
        "summary": "Negative review citing slow pacing, an unlikeable protagonist, and a rushed ending. Reviewer would not recommend.",
        "error": None,
    },
    {
        "sentiment": "positive",
        "score": 4,
        "summary": "Mostly positive, liked the world-building and dialogue. Noted the middle section was slow. Strong ending saves it.",
        "error": None,
    },
]


def main():
    logger.info("running offline demo (no network or api key needed)")
    logger.info("target url: http://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html")

    records = []

    for i, (review, llm_result) in enumerate(zip(SAMPLE_REVIEWS, MOCK_LLM_RESULTS), 1):
        logger.info(f"[{i}/{len(SAMPLE_REVIEWS)}] processing review by {review['author']}")

        chunks = preprocess_review(review["text"])
        logger.info(f"  cleaned text -> {len(chunks)} chunk(s)")
        logger.info(f"  llm result  -> {llm_result['sentiment']} (score: {llm_result['score']})")

        records.append({
            "author": review["author"],
            "rating": review["rating"],
            "date": review["date"],
            "title": review["title"],
            "text_original": review["text"],
            "text_cleaned": chunks[0][:300] if chunks else "",
            "chunks": len(chunks),
            "sentiment": llm_result["sentiment"],
            "sentiment_score": llm_result["score"],
            "summary": llm_result["summary"],
            "error": llm_result["error"],
            "url": review["url"],
        })

    paths = save_results(records)
    print_summary(records)

    print("files saved:")
    for fmt, path in paths.items():
        print(f"  {fmt}: {path}")

    print("\nfirst record as json:")
    print(json.dumps(records[0], indent=2))


if __name__ == "__main__":
    main()
