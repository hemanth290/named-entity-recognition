# main file for my NER project
# idea is simple - logistic regression predicts a tag for every word
# dates I am finding with regex because date pattern is fixed, ML is not needed there

import re
import pickle
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

# these words usually come before a name / company / place
# example - "works at Google", "in Bangalore", "attended by Amit"
person_hint_words = {"mr", "mrs", "miss", "dr", "by", "friend"}
org_hint_words = {"at", "joined", "to", "company"}
loc_hint_words = {"in", "from", "to", "visited", "at"}

# matches 28 December 2026, 28/12/2026 and 2026-12-28 type dates
date_pattern = re.compile(
    r"\b(\d{1,2}\s+(January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+\d{4}"
    r"|\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2})\b"
)


def tokenize(text):
    # splitting into words but also keeping start/end
    # frontend needs start/end to highlight the name
    words_list = []
    for m in re.finditer(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]", text):
        words_list.append({
            "text": m.group(),
            "start": m.start(),
            "end": m.end(),
        })
    return words_list


def word_shape(word):
    # Rahul -> Xxxxx, TCS -> XXX, delhi -> xxxxx
    # this helps model understand capital pattern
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
    # features for one word. tokens is just list of words (strings)
    word = tokens[index]
    lower = word.lower()

    feat = {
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

    # previous word is very useful. after "at" mostly company comes,
    # after "in" mostly place comes
    if index > 0:
        prev_word = tokens[index - 1]
        feat["prev.lower"] = prev_word.lower()
        feat["prev.is_title"] = prev_word.istitle()
        feat["prev.is_person_hint"] = prev_word.lower() in person_hint_words
        feat["prev.is_org_hint"] = prev_word.lower() in org_hint_words
        feat["prev.is_loc_hint"] = prev_word.lower() in loc_hint_words
    else:
        feat["BOS"] = True

    if index < len(tokens) - 1:
        next_word = tokens[index + 1]
        feat["next.lower"] = next_word.lower()
        feat["next.is_title"] = next_word.istitle()
    else:
        feat["EOS"] = True

    return feat


def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def tags_to_entities(text, tokens, tags):
    # converting BIO tags back to full names
    # B-PERSON I-PERSON -> one entity "Rahul Sharma"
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

    all_features = [token_features(words, i) for i in range(len(words))]
    tags = list(model.predict(all_features))

    # small fix - sometimes model gives I- tag without B- before it
    # in that case just treat it as starting of entity
    for i, tag in enumerate(tags):
        if tag.startswith("I-") and (i == 0 or tags[i - 1] == "O"):
            tags[i] = "B-" + tag[2:]

    entities = tags_to_entities(text, tokens, tags)

    # adding dates separately using regex
    for m in date_pattern.finditer(text):
        entities.append({
            "text": m.group(),
            "label": "DATE",
            "start": m.start(),
            "end": m.end(),
        })

    entities.sort(key=lambda e: e["start"])
    return entities
