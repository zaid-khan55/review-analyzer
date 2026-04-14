# product review analyzer

scrapes product reviews from an e-commerce page, cleans the text, and uses an LLM to summarize sentiment. outputs everything to CSV and JSON.

## chosen url

```
http://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html
```

I chose books.toscrape.com because it's a site literally built for scraping practice - no CAPTCHAs, no rate limiting, no robots.txt issues. Amazon would've been more realistic but it blocks scrapers pretty aggressively so you end up fighting the site more than building the actual thing. Amazon support is still in the code and works sometimes, but the demo uses books.toscrape.

## project structure

```
review_analyzer/
├── main.py              # run this
├── demo_offline.py      # demo without api key or internet
├── requirements.txt
├── README.md
├── src/
│   ├── scraper.py       # web scraping logic
│   ├── preprocessor.py  # text cleaning and chunking
│   ├── llm_client.py    # openai api wrapper
│   └── storage.py       # saves csv + json output
└── tests/
    └── test_pipeline.py
```

## setup

```bash
git clone <your-repo-url>
cd review_analyzer
pip install -r requirements.txt
```

set your api key (don't hardcode it):

```bash
# mac/linux
export OPENAI_API_KEY="sk-..."

# windows
set OPENAI_API_KEY=sk-...
```

optional env vars:
- `OPENAI_BASE_URL` - point to a local model like ollama instead of openai
- `LLM_MODEL` - change the model, defaults to gpt-3.5-turbo

## running it

demo mode (easiest, uses the books.toscrape url above):
```bash
python main.py --demo
```

custom url:
```bash
python main.py --url "http://books.toscrape.com/catalogue/sapiens_996/index.html"
```

scraping only, no llm (no api key needed):
```bash
python main.py --demo --skip-llm
```

fully offline demo (no network at all):
```bash
python demo_offline.py
```

all options:
```
--url          product page to scrape
--demo         use the built-in demo url
--output-dir   where to save files (default: output/)
--model        llm model name (default: gpt-3.5-turbo)
--max-tokens   max tokens per chunk (default: 800)
--skip-llm     scrape only, skip analysis
--verbose      show debug logs
```

## running tests

```bash
pytest tests/ -v
```

all tests pass without an api key - the llm calls are mocked with monkeypatch.

## output

files land in `output/` with a timestamp like `reviews_20240315_143022.csv`.

csv columns: author, rating, date, title, text_original, text_cleaned, chunks, sentiment, sentiment_score, summary, error, url

## how it works

**scraping**: detects the site from the url and picks the right parser. books.toscrape and amazon have dedicated parsers, everything else falls back to grabbing paragraph text. retries failed requests up to 3 times with increasing delays.

**preprocessing**: normalizes unicode (handles smart quotes, en dashes, non-breaking spaces etc that show up from scraping), strips leftover html tags, collapses whitespace. if a review is really long it splits into chunks by paragraph, then sentence, then hard slice as a last resort - this avoids hitting the llm's token limit.

**llm**: sends each chunk to the api and asks for json back with sentiment, a 1-5 score, and a short summary. retries on rate limit errors with exponential backoff. if a review was split into multiple chunks it merges the results using majority vote for sentiment and average for score.

**output**: saves csv with utf-8 BOM (so excel opens it without garbling) and json. both are timestamped so you don't overwrite previous runs.

## limitations

- amazon bot detection will block most requests without additional setup (rotating proxies, browser automation etc)
- token counting is approximate (chars/4) - could use tiktoken for exact counts but didn't want the extra dependency
- only tested on a few sites, generic scraper is very basic
- no pagination for generic sites, only amazon
