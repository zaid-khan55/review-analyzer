import re
import time
import logging
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# just spoofing a normal browser so sites don't block us immediately
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}

STAR_MAP = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}


class Review:
    def __init__(self):
        self.author = "Anonymous"
        self.rating = None
        self.date = ""
        self.title = ""
        self.text = ""
        self.verified = False
        self.url = ""


def fetch_page(url, retries=3, delay=2.0):
    """try to get a page, retry a few times if it fails"""
    for attempt in range(1, retries + 1):
        try:
            logger.info(f"fetching {url} (attempt {attempt})")
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding  # fixes weird encoding issues
            return BeautifulSoup(resp.text, "html.parser")
        except requests.exceptions.HTTPError as e:
            logger.warning(f"http error on attempt {attempt}: {e}")
        except requests.exceptions.RequestException as e:
            logger.warning(f"request failed on attempt {attempt}: {e}")

        if attempt < retries:
            time.sleep(delay * attempt)

    logger.error(f"giving up on {url} after {retries} tries")
    return None


# --- books.toscrape.com scraper ---
# chose this site because amazon blocks scrapers really aggressively,
# books.toscrape.com is literally built for practicing scraping

def scrape_books_to_scrape(url):
    page = fetch_page(url)
    if not page:
        return []

    title_tag = page.select_one("div.product_main h1")
    title = title_tag.get_text(strip=True) if title_tag else "Unknown"

    rating_tag = page.select_one("p.star-rating")
    rating_word = rating_tag["class"][1] if rating_tag else "One"
    rating = STAR_MAP.get(rating_word, 0)

    price_tag = page.select_one("p.price_color")
    price = price_tag.get_text(strip=True) if price_tag else "N/A"

    avail_tag = page.select_one("p.availability")
    availability = avail_tag.get_text(strip=True) if avail_tag else "N/A"

    desc_tag = page.select_one("article.product_page > p")
    description = desc_tag.get_text(strip=True) if desc_tag else ""

    upc_row = page.find("th", string="UPC")
    upc = upc_row.find_next_sibling("td").get_text(strip=True) if upc_row else "N/A"

    # build a fake "review" from the product description since the site has no real reviews
    review_text = f"Product: {title}\nPrice: {price} | Availability: {availability} | UPC: {upc}\n\nDescription:\n{description}"

    r = Review()
    r.author = "Product Listing"
    r.rating = rating
    r.title = title
    r.text = review_text
    r.url = url

    logger.info(f"scraped: {title} ({rating}/5 stars)")
    return [r]


# --- amazon scraper ---
# NOTE: amazon will often return captcha pages in production, this works sometimes
# would need proxies/selenium for reliable scraping at scale

def _parse_amazon_card(card):
    r = Review()

    author_tag = card.select_one("span.a-profile-name")
    r.author = author_tag.get_text(strip=True) if author_tag else "Anonymous"

    # try both possible selectors for the star rating
    rating_tag = card.select_one("i[data-hook='review-star-rating'] span, i[data-hook='cmps-review-star-rating'] span")
    if rating_tag:
        m = re.search(r"([\d.]+) out of", rating_tag.get_text())
        r.rating = float(m.group(1)) if m else None

    date_tag = card.select_one("span[data-hook='review-date']")
    r.date = date_tag.get_text(strip=True) if date_tag else ""

    title_tag = card.select_one("a[data-hook='review-title'] span:not(.a-icon-alt), span[data-hook='review-title']")
    r.title = title_tag.get_text(strip=True) if title_tag else ""

    body_tag = card.select_one("span[data-hook='review-body'] span")
    r.text = body_tag.get_text(strip=True) if body_tag else ""

    verified_tag = card.select_one("span[data-hook='avp-badge']")
    r.verified = verified_tag is not None

    return r


def scrape_amazon(url, max_pages=3):
    reviews = []
    parsed = urlparse(url)
    base = f"{parsed.scheme}://{parsed.netloc}"

    asin_match = re.search(r"/dp/([A-Z0-9]{10})", url)
    if not asin_match:
        logger.warning("couldn't find ASIN in URL, scraping page directly")
        page = fetch_page(url)
        if not page:
            return []
        cards = page.select("[data-hook='review']")
        return [_parse_amazon_card(c) for c in cards]

    asin = asin_match.group(1)

    for page_num in range(1, max_pages + 1):
        review_url = f"{base}/product-reviews/{asin}?pageNumber={page_num}&sortBy=recent&reviewerType=all_reviews"

        page = fetch_page(review_url, delay=3.0)
        if not page:
            break

        cards = page.select("[data-hook='review']")
        if not cards:
            logger.info(f"no reviews on page {page_num}, done")
            break

        for card in cards:
            r = _parse_amazon_card(card)
            r.url = review_url
            reviews.append(r)
            logger.info(f"  got review from {r.author}")

        time.sleep(2)  # be polite

    logger.info(f"scraped {len(reviews)} amazon reviews total")
    return reviews


def scrape_generic(url):
    """fallback for unknown sites - just grab all the paragraph text"""
    page = fetch_page(url)
    if not page:
        return []

    # grab paragraphs that are at least somewhat substantial
    paragraphs = [p.get_text(strip=True) for p in page.find_all("p") if len(p.get_text(strip=True)) > 30]
    text = "\n\n".join(paragraphs[:20])

    r = Review()
    r.text = text
    r.url = url
    r.title = page.title.get_text(strip=True) if page.title else "Page"
    return [r]


def scrape_reviews(url):
    domain = urlparse(url).netloc.lower()

    if "books.toscrape.com" in domain:
        return scrape_books_to_scrape(url)
    elif "amazon." in domain:
        return scrape_amazon(url)
    else:
        logger.info(f"unknown site ({domain}), using generic scraper")
        return scrape_generic(url)
