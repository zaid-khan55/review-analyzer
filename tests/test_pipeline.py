
import json
import sys
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessor import normalize_text, remove_noise, chunk_text, estimate_tokens, preprocess_review
from src.storage import build_dataframe


# --- preprocessor tests ---

def test_normalize_strips_whitespace():
    assert normalize_text("  hello  ") == "hello"

def test_normalize_smart_quotes():
    result = normalize_text("\u201cHello\u201d it\u2019s fine")
    assert '"Hello"' in result
    assert "it's fine" in result

def test_normalize_collapses_newlines():
    result = normalize_text("para1\n\n\n\n\npara2")
    assert "\n\n\n" not in result

def test_normalize_empty():
    assert normalize_text("") == ""

def test_normalize_removes_control_chars():
    result = normalize_text("hello\x00world!")
    assert "\x00" not in result
    assert "hello" in result

def test_remove_noise_strips_html():
    result = remove_noise("<b>Bold</b> text")
    assert "<b>" not in result
    assert "Bold" in result

def test_remove_noise_replaces_urls():
    result = remove_noise("check out https://example.com for details")
    assert "https://example.com" not in result
    assert "[URL]" in result

def test_remove_noise_repeated_punctuation():
    result = remove_noise("Amazing!!!!!!!")
    assert "!!!!!!!" not in result

def test_chunk_short_text_unchanged():
    text = "this is a short review"
    chunks = chunk_text(text, max_tokens=100)
    assert len(chunks) == 1
    assert chunks[0] == text

def test_chunk_long_text_splits():
    text = ("word " * 2000).strip()
    chunks = chunk_text(text, max_tokens=100)
    assert len(chunks) > 1
    for chunk in chunks:
        assert estimate_tokens(chunk) <= 110

def test_chunk_empty_doesnt_crash():
    result = chunk_text("", max_tokens=100)
    assert isinstance(result, list)

def test_preprocess_returns_list():
    result = preprocess_review("great product, would buy again")
    assert isinstance(result, list)
    assert len(result) >= 1

def test_preprocess_removes_html():
    result = preprocess_review("<p>Great product</p>")
    assert all("<p>" not in c for c in result)

def test_preprocess_empty_returns_empty():
    assert preprocess_review("") == []


# --- storage tests ---

def test_dataframe_basic():
    records = [
        {"author": "Alice", "rating": 5, "summary": "loved it"},
        {"author": "Bob", "rating": 1, "summary": "terrible"},
    ]
    df = build_dataframe(records)
    assert len(df) == 2
    assert "author" in df.columns

def test_dataframe_empty():
    assert build_dataframe([]).empty

def test_dataframe_column_order():
    records = [{"url": "x", "author": "A", "sentiment": "positive",
                "rating": 4, "summary": "good", "title": "T",
                "date": "2024", "text_original": "...", "text_cleaned": "...",
                "chunks": 1, "error": None, "sentiment_score": 4}]
    df = build_dataframe(records)
    cols = list(df.columns)
    assert cols.index("author") < cols.index("url")


# --- llm client tests (mocked so no api key needed) ---

def test_llm_parse_good_response(monkeypatch):
    import src.llm_client as lc
    fake_response = json.dumps({"sentiment": "positive", "score": 5, "summary": "great product"})
    monkeypatch.setattr(lc, "_call_api", lambda *a, **kw: fake_response)
    monkeypatch.setattr(lc, "get_client", lambda: None)

    result = lc.analyze_review("i love this!")
    assert result["sentiment"] == "positive"
    assert result["score"] == 5
    assert result["error"] is None

def test_llm_handles_no_response(monkeypatch):
    import src.llm_client as lc
    monkeypatch.setattr(lc, "_call_api", lambda *a, **kw: None)
    monkeypatch.setattr(lc, "get_client", lambda: None)

    result = lc.analyze_review("some review text")
    assert result["error"] is not None
    assert result["sentiment"] == "unknown"

def test_llm_handles_bad_json(monkeypatch):
    import src.llm_client as lc
    monkeypatch.setattr(lc, "_call_api", lambda *a, **kw: "this is not json")
    monkeypatch.setattr(lc, "get_client", lambda: None)

    result = lc.analyze_review("some review")
    assert result["error"] is not None

def test_llm_strips_markdown_fences(monkeypatch):
    import src.llm_client as lc
    wrapped = "```json\n" + json.dumps({"sentiment": "neutral", "score": 3, "summary": "meh"}) + "\n```"
    monkeypatch.setattr(lc, "_call_api", lambda *a, **kw: wrapped)
    monkeypatch.setattr(lc, "get_client", lambda: None)

    result = lc.analyze_review("average product")
    assert result["sentiment"] == "neutral"
    assert result["error"] is None

# def test_amazon_live():
#     # skipping - needs real network + would get rate limited in ci
#     pass