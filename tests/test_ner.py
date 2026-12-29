# small tests I wrote to check basic things are working
# run from project root:
#   python tests/test_ner.py
# or with pytest:
#   python -m pytest tests/ -v

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from ner import tokenize, token_features, tags_to_entities, predict, load_model


def test_tokenize_keeps_positions():
    text = "Rahul works in Delhi."
    tokens = tokenize(text)
    assert tokens[0]["text"] == "Rahul"
    assert text[tokens[0]["start"]:tokens[0]["end"]] == "Rahul"
    assert tokens[-1]["text"] == "."


def test_features_have_capital_info():
    features = token_features(["Rahul", "works"], 0)
    assert features["word.is_title"] is True
    assert features["is_first"] is True


def test_tags_to_entities():
    text = "Rahul Sharma works"
    tokens = tokenize(text)
    entities = tags_to_entities(text, tokens, ["B-PERSON", "I-PERSON", "O"])
    assert entities[0]["text"] == "Rahul Sharma"
    assert entities[0]["label"] == "PERSON"


def test_predict_finds_person_org_place():
    model = load_model()
    assert model is not None, "Run backend/train.py first"
    entities = predict("Rahul Sharma works at Google in Bangalore.", model)
    labels = {e["label"] for e in entities}
    assert "PERSON" in labels
    assert "ORG" in labels
    assert "LOC" in labels


def test_predict_finds_date():
    model = load_model()
    entities = predict("The meeting is on 28 December 2026.", model)
    dates = [e for e in entities if e["label"] == "DATE"]
    assert len(dates) == 1
    assert dates[0]["text"] == "28 December 2026"


if __name__ == "__main__":
    test_tokenize_keeps_positions()
    test_features_have_capital_info()
    test_tags_to_entities()
    test_predict_finds_person_org_place()
    test_predict_finds_date()
    print("All tests passed")
