"""Text cleaning helpers. The notebook and the web app MUST use this same file."""
import re


def clean_text(text):
    """Heavy cleaning for TF-IDF models."""
    text = str(text).lower()
    text = re.sub(r"&amp;|&lt;|&gt;|&#\d+;", " ", text)   # html leftovers
    text = re.sub(r"http\S+|www\.\S+", " ", text)          # links
    text = re.sub(r"\brt\b", " ", text)                    # retweet tag
    text = re.sub(r"@\w+", " ", text)                      # @mentions
    text = re.sub(r"[^a-z\s]", " ", text)                  # numbers, symbols
    text = re.sub(r"\s+", " ", text).strip()
    return text


def light_clean(text):
    """Light cleaning for transformers (keeps punctuation and word order)."""
    text = str(text)
    text = re.sub(r"&amp;|&lt;|&gt;|&#\d+;", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\bRT\b", " ", text)
    text = re.sub(r"@\w+", "@user", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
