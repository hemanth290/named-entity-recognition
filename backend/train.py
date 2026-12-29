"""
Train the NER model and check its score.

Run:  python train.py
It trains on 80% sentences, tests on remaining 20%,
prints precision / recall / F1 and saves model.pkl
"""

import json
import pickle
import random
import os

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_recall_fscore_support

from data.sample_data import make_sentences
from ner import token_features, MODEL_PATH


def get_entities(tags):
    """Convert BIO tags of one sentence into set of (start, end, label)."""
    entities = set()
    start = None
    label = None
    for i, tag in enumerate(tags + ["O"]):
        if tag.startswith("B-") or tag == "O":
            if start is not None:
                entities.add((start, i - 1, label))
            start = i if tag.startswith("B-") else None
            label = tag[2:] if tag.startswith("B-") else None
        elif tag.startswith("I-") and start is None:
            start = i
            label = tag[2:]
    return entities


def main():
    sentences = make_sentences()
    random.seed(42)
    random.shuffle(sentences)

    split = int(len(sentences) * 0.8)
    train_data = sentences[:split]
    test_data = sentences[split:]

    X_train, y_train = [], []
    for sentence in train_data:
        words = [word for word, tag in sentence]
        for i, (word, tag) in enumerate(sentence):
            X_train.append(token_features(words, i))
            y_train.append(tag)

    model = Pipeline([
        ("vectorizer", DictVectorizer(sparse=True)),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    model.fit(X_train, y_train)

    # check score on test sentences (entity level, not word level)
    total_true = total_pred = total_correct = 0
    y_true_all, y_pred_all = [], []

    for sentence in test_data:
        words = [word for word, tag in sentence]
        true_tags = [tag for word, tag in sentence]
        features = [token_features(words, i) for i in range(len(words))]
        pred_tags = list(model.predict(features))

        y_true_all.extend(true_tags)
        y_pred_all.extend(pred_tags)

        true_entities = get_entities(true_tags)
        pred_entities = get_entities(pred_tags)
        total_true += len(true_entities)
        total_pred += len(pred_entities)
        total_correct += len(true_entities & pred_entities)

    precision = total_correct / total_pred if total_pred else 0
    recall = total_correct / total_true if total_true else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

    token_p, token_r, token_f1, _ = precision_recall_fscore_support(
        y_true_all, y_pred_all, average="weighted", zero_division=0
    )

    metrics = {
        "train_sentences": len(train_data),
        "test_sentences": len(test_data),
        "entity_precision": round(precision, 4),
        "entity_recall": round(recall, 4),
        "entity_f1": round(f1, 4),
        "token_f1_weighted": round(float(token_f1), 4),
    }

    print("Training done")
    print("Train sentences:", len(train_data))
    print("Test sentences :", len(test_data))
    print(f"Entity precision: {precision:.4f}")
    print(f"Entity recall   : {recall:.4f}")
    print(f"Entity F1 score : {f1:.4f}")
    print(f"Token F1 (weighted): {token_f1:.4f}")
    print()
    print("Note: data is small and hand-made, so score will be high.")
    print("On real news text, score will be lower.")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    metrics_path = os.path.join(os.path.dirname(__file__), "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("Model saved to", MODEL_PATH)


if __name__ == "__main__":
    main()
