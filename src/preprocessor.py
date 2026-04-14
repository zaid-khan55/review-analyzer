import re
import logging
import unicodedata

logger = logging.getLogger(__name__)

# rough estimate: ~4 chars per token for english text (good enough without tiktoken)
CHARS_PER_TOKEN = 4
DEFAULT_MAX_TOKENS = 800


def normalize_text(text):
    """clean up unicode mess, smart quotes, weird whitespace etc"""
    if not text:
        return ""

    # NFC normalization handles accented chars and composed forms
    text = unicodedata.normalize("NFC", text)

    # replace the usual suspects that show up from scraping
    replacements = {
        "\u2019": "'",   # right single quote
        "\u2018": "'",   # left single quote
        "\u201c": '"',   # left double quote
        "\u201d": '"',   # right double quote
        "\u2013": "-",   # en dash
        "\u2014": "--",  # em dash
        "\u00a0": " ",   # non-breaking space (this one trips people up)
        "\u00ad": "",    # soft hyphen
        "&amp;": "&",
        "&lt;": "<",
        "&gt;": ">",
        "&nbsp;": " ",
        "&#39;": "'",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    # strip control chars but keep newlines and tabs
    text = "".join(c for c in text if unicodedata.category(c) != "Cc" or c in "\n\t")

    # collapse whitespace
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)  # max 2 newlines in a row
    text = text.strip()

    return text


def remove_noise(text):
    """strip html tags, urls, repeated punctuation"""
    # remove any html tags that slipped through
    text = re.sub(r"<[^>]+>", " ", text)

    # replace urls with placeholder
    text = re.sub(r"https?://\S+", "[URL]", text)

    # collapse things like "!!!!!!" to "!!!"
    text = re.sub(r"([!?.]){3,}", r"\1\1\1", text)

    return text.strip()


def estimate_tokens(text):
    return max(1, len(text) // CHARS_PER_TOKEN)


def chunk_text(text, max_tokens=DEFAULT_MAX_TOKENS):
    """split text into chunks that fit in the LLM context window.
    tries to split on paragraph breaks first, then sentences, then hard slices.
    """
    if estimate_tokens(text) <= max_tokens:
        return [text]

    max_chars = max_tokens * CHARS_PER_TOKEN
    chunks = []
    current = ""

    paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]

    for para in paragraphs:
        candidate = (current + "\n\n" + para).strip() if current else para

        if estimate_tokens(candidate) <= max_tokens:
            current = candidate
        else:
            if current:
                chunks.append(current)

            # paragraph itself is too big, split by sentence
            if estimate_tokens(para) > max_tokens:
                sentences = re.split(r"(?<=[.!?])\s+", para)
                current = ""
                for sent in sentences:
                    candidate = (current + " " + sent).strip() if current else sent
                    if estimate_tokens(candidate) <= max_tokens:
                        current = candidate
                    else:
                        if current:
                            chunks.append(current)
                        # single sentence is still too long, just hard slice it
                        if estimate_tokens(sent) > max_tokens:
                            for i in range(0, len(sent), max_chars):
                                chunks.append(sent[i:i + max_chars])
                            current = ""
                        else:
                            current = sent
            else:
                current = para

    if current:
        chunks.append(current)

    logger.debug(f"split into {len(chunks)} chunks")
    return chunks or [text[:max_chars]]


def preprocess_review(text, max_tokens=DEFAULT_MAX_TOKENS):
    """main entry point - clean and chunk a review for the LLM"""
    text = normalize_text(text)
    text = remove_noise(text)

    if not text:
        return []

    return chunk_text(text, max_tokens=max_tokens)
