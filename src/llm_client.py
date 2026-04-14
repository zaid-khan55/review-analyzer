import os
import time
import json
import logging
from collections import Counter

import openai

logger = logging.getLogger(__name__)

_client = None

# prompt telling the model what to return - keeping it simple and direct
SYSTEM_PROMPT = """you are analyzing product reviews.
for each review return a json object with exactly these keys:
- "sentiment": one of positive, negative, neutral, mixed
- "score": integer from 1 (very negative) to 5 (very positive)
- "summary": 1-2 sentence summary of the main points

only return json, no markdown, no extra text."""


def get_client():
    global _client
    if _client is not None:
        return _client

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY not set - please export it before running")

    kwargs = {"api_key": api_key}

    # allow overriding the base url for local models like ollama
    base_url = os.environ.get("OPENAI_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
        logger.info(f"using custom api url: {base_url}")

    _client = openai.OpenAI(**kwargs)
    return _client


def _call_api(prompt, model, temperature, max_tokens, retries):
    """make the api call with retries and backoff"""
    client = get_client()
    delay = 2.0

    for attempt in range(1, retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content or ""

        except openai.RateLimitError:
            wait = delay * (2 ** (attempt - 1))
            logger.warning(f"rate limited, waiting {wait:.0f}s (attempt {attempt}/{retries})")
            time.sleep(wait)

        except openai.APIConnectionError as e:
            logger.error(f"connection error on attempt {attempt}: {e}")
            if attempt < retries:
                time.sleep(delay)

        except openai.APIStatusError as e:
            logger.error(f"api error {e.status_code} on attempt {attempt}: {e.message}")
            # retry on 5xx errors, give up on 4xx
            if e.status_code >= 500 and attempt < retries:
                time.sleep(delay * attempt)
            else:
                break

    logger.error("all retries failed")
    return None


def analyze_review(text, model="gpt-3.5-turbo", temperature=0.2, max_response_tokens=300, retries=4):
    """send a single review chunk to the llm and parse the response"""
    model = os.environ.get("LLM_MODEL", model)

    prompt = f"analyze this review:\n\n{text}"

    raw = _call_api(prompt, model=model, temperature=temperature,
                    max_tokens=max_response_tokens, retries=retries)

    result = {
        "sentiment": "unknown",
        "score": None,
        "summary": "",
        "raw_response": raw or "",
        "error": None,
    }

    if not raw:
        result["error"] = "no response from api"
        return result

    # sometimes models wrap json in markdown fences even when told not to
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        cleaned = "\n".join(lines[1:]).rstrip("`").strip()

    try:
        parsed = json.loads(cleaned)
        result["sentiment"] = str(parsed.get("sentiment", "unknown")).lower()
        result["score"] = parsed.get("score")
        result["summary"] = str(parsed.get("summary", ""))
    except json.JSONDecodeError as e:
        logger.warning(f"couldn't parse json response: {e} | raw: {raw[:150]}")
        result["error"] = f"json parse error: {e}"
        result["summary"] = raw[:500]  # at least save something

    return result


def analyze_chunks(chunks, **kwargs):
    """analyze each chunk separately then merge the results.
    uses majority vote for sentiment and mean for score.
    """
    if not chunks:
        return {"sentiment": "unknown", "score": None, "summary": "", "error": "empty input"}

    results = [analyze_review(chunk, **kwargs) for chunk in chunks]

    # only merge the ones that worked
    good = [r for r in results if not r["error"]]
    if not good:
        return results[0]

    sentiment_counts = Counter(r["sentiment"] for r in good)
    final_sentiment = sentiment_counts.most_common(1)[0][0]

    scores = [r["score"] for r in good if r["score"] is not None]
    final_score = round(sum(scores) / len(scores), 1) if scores else None

    summaries = [r["summary"] for r in good if r["summary"]]
    final_summary = " | ".join(summaries) if len(summaries) > 1 else (summaries[0] if summaries else "")

    return {
        "sentiment": final_sentiment,
        "score": final_score,
        "summary": final_summary,
        "raw_response": " ||| ".join(r["raw_response"] for r in good),
        "error": None,
        "chunks_analyzed": len(good),
    }
