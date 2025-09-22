import re

def tokenize(text: str):
    """
    Simple tokenizer: lowercase, remove non-alphanumeric, split by whitespace.
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()
