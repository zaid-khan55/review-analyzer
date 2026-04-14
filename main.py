#!/usr/bin/env python3
# main entry point - run this to scrape and analyze reviews
#
# usage examples:
#   python main.py --url "http://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html"
#   python main.py --demo
#   python main.py --url "https://www.amazon.com/dp/B08N5WRWNW" --max-pages 2
#   python main.py --demo --skip-llm   (scraping only, no api key needed)

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.scraper import scrape_reviews
from src.preprocessor import preprocess_review
from src.llm_client import analyze_chunks
from src.storage import save_results, print_summary

DEMO_URL = "http://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html"


def setup_logging(verbose=False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        level=level,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("review_analyzer.log", encoding="utf-8"),
        ],
    )


def get_args():
    parser = argparse.ArgumentParser(description="scrape product reviews and analyze them with an LLM")
    parser.add_argument("--url", type=str, help="product page url to scrape")
    parser.add_argument("--demo", action="store_true", help=f"use demo url: {DEMO_URL}")
    parser.add_argument("--output-dir", default="output", help="where to save output files (default: output/)")
    parser.add_argument("--model", default="gpt-3.5-turbo", help="llm model to use")
    parser.add_argument("--max-tokens", type=int, default=800, help="max tokens per chunk sent to llm")
    parser.add_argument("--skip-llm", action="store_true", help="scrape only, skip llm analysis")
    parser.add_argument("--verbose", action="store_true", help="show debug logs")
    return parser.parse_args()


def run_pipeline(url, args):
    logger = logging.getLogger(__name__)
    logger.info(f"starting scrape: {url}")

    # step 1: scrape
    reviews = scrape_reviews(url)
    if not reviews:
        logger.error("no reviews found, exiting")
        return []

    logger.info(f"got {len(reviews)} review(s)")
    records = []

    for i, review in enumerate(reviews, 1):
        logger.info(f"processing {i}/{len(reviews)}: '{review.author}'")

        # step 2: clean and chunk the text
        chunks = preprocess_review(review.text, max_tokens=args.max_tokens)
        # just store a preview of the cleaned text, not the whole thing
        cleaned_preview = chunks[0][:300] + "..." if chunks and len(chunks[0]) > 300 else (chunks[0] if chunks else "")

        record = {
            "author": review.author,
            "rating": review.rating,
            "date": review.date,
            "title": review.title,
            "text_original": review.text,
            "text_cleaned": cleaned_preview,
            "chunks": len(chunks),
            "url": review.url,
        }

        # step 3: analyze with llm (or skip if --skip-llm)
        if args.skip_llm or not chunks:
            record.update({"sentiment": "skipped", "sentiment_score": None, "summary": "", "error": None})
        else:
            analysis = analyze_chunks(chunks, model=args.model)
            record.update({
                "sentiment": analysis.get("sentiment"),
                "sentiment_score": analysis.get("score"),
                "summary": analysis.get("summary"),
                "error": analysis.get("error"),
            })

        records.append(record)

    return records


def main():
    args = get_args()
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    if args.demo:
        url = DEMO_URL
        logger.info(f"demo mode, using: {url}")
    elif args.url:
        url = args.url
    else:
        print("error: need --url or --demo")
        print(f'  example: python main.py --url "{DEMO_URL}"')
        sys.exit(1)

    records = run_pipeline(url, args)
    if not records:
        sys.exit(1)

    # step 4: save and print
    paths = save_results(records, output_dir=args.output_dir)
    print_summary(records)

    print("saved to:")
    for fmt, path in paths.items():
        print(f"  {fmt}: {path}")


if __name__ == "__main__":
    main()
