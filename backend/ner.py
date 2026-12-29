"""
Main NER logic: tokenizing, features and prediction.

Approach is simple and honest:
- A logistic regression model learns BIO tags from token features
  (capital letter, word ending, previous/next word, position etc.)
- Dates like 28 December 2026 or 28/12/2026 are found with a regex
  rule, because dates follow a fixed pattern.
"""

import re
import pickle
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

# words that often come just before a person / company / place
PERSON_HINTS = {"mr", "mrs", "miss", "dr", "by", "friend"}
ORG_HINTS = {"at", "joined", "to", "company"}
LOC_HINTS = {"in", "from", "to", "visited", "at"}

DATE_PATTERN = re.compile(
    r"\b(\d{1,2}\s+(January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+\d{4}"
    r"|\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2})\b"
)


def tokenize(text):
    """Split text into words and keep start/end position of each word."""
    tokens = []
    for match in re.finditer(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]", text):
        tokens.append({
            "text": match.group(),
            "start": match.start(),
            "end": match.end(),
        })
    return tokens


def word_shape(word):
    # Rahul -> Xxxxx, TCS -> XXX, delhi -> xxxxx
    shape = ""
    for ch in word:
        if ch.isupper():
            shape += "X"
        elif ch.islower():
            shape += "x"
        elif ch.isdigit():
            shape += "9"
        else:
            shape += ch
    return shape


def token_features(tokens, index):
    """Features for one token. tokens is a list of plain words."""
    word = tokens[index]
    lower = word.lower()

    features = {
        "bias": 1.0,
        "word.lower": lower,
        "word.shape": word_shape(word),
        "word.is_title": word.istitle(),
        "word.is_upper": word.isupper(),
        "word.is_digit": word.isdigit(),
        "word.suffix3": lower[-3:],
        "word.prefix3": lower[:3],
        "position": index,
        "is_first": index == 0,
    }

    if index > 0:
        prev = tokens[index - 1]
        features["prev.lower"] = prev.lower()
        features["prev.is_title"] = prev.istitle()
        features["prev.is_person_hint"] = prev.lower() in PERSON_HINTS
        features["prev.is_org_hint"] = prev.lower() in ORG_HINTS
        features["prev.is_loc_hint"] = prev.lower() in LOC_HINTS
    else:
        features["BOS"] = True

    if index < len(tokens) - 1:
        nxt = tokens[index + 1]
        features["next.lower"] = nxt.lower()
        features["next.is_title"] = nxt.istitle()
    else:
        features["EOS"] = True

    return features


def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def tags_to_entities(text, tokens, tags):
    """Convert BIO tags back into entities with start/end positions."""
    entities = []
    current = None

    for token, tag in zip(tokens, tags):
        if tag.startswith("B-"):
            if current:
                entities.append(current)
            current = {
                "text": token["text"],
                "label": tag[2:],
                "start": token["start"],
                "end": token["end"],
            }
        elif tag.startswith("I-") and current and current["label"] == tag[2:]:
            current["text"] = text[current["start"]:token["end"]]
            current["end"] = token["end"]
        else:
            if current:
                entities.append(current)
                current = None

    if current:
        entities.append(current)
    return entities


def predict(text, model=None):
    if model is None:
        model = load_model()
    if model is None:
        raise RuntimeError("Model not found. Run train.py first.")

    tokens = tokenize(text)
    words = [t["text"] for t in tokens]
    if not words:
        return []

    features = [token_features(words, i) for i in range(len(words))]
    tags = list(model.predict(features))

    # small cleanup: I- tag without B- before it becomes B-
    for i, tag in enumerate(tags):
        if tag.startswith("I-") and (i == 0 or tags[i - 1] == "O"):
            tags[i] = "B-" + tag[2:]

    entities = tags_to_entities(text, tokens, tags)

    # dates are found by rule, they follow a fixed pattern
    for match in DATE_PATTERN.finditer(text):
        entities.append({
            "text": match.group(),
            "label": "DATE",
            "start": match.start(),
            "end": match.end(),
        })

    entities.sort(key=lambda e: e["start"])
    return entities
