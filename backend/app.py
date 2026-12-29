# Flask backend for my NER project
# first run train.py, then python app.py
# API will run on http://localhost:5000

from flask import Flask, request, jsonify
from flask_cors import CORS

from ner import predict, load_model

app = Flask(__name__)
CORS(app)  # frontend is on different port so CORS is needed

ner_model = load_model()

sample_sentences = [
    "Rahul Sharma works at Google in Bangalore.",
    "Priya Patel joined Microsoft last year and moved to Hyderabad.",
    "The meeting in New Delhi was attended by Amit Kumar on 28 December 2026.",
    "Sneha Reddy and Arjun Mehta visited Mumbai together.",
]


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": ner_model is not None,
    })


@app.route("/labels")
def labels():
    return jsonify({
        "labels": ["PERSON", "ORG", "LOC", "DATE"],
    })


@app.route("/examples")
def examples():
    return jsonify({"examples": sample_sentences})


@app.route("/predict", methods=["POST"])
def predict_entities():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "Please send some text"}), 400

    if ner_model is None:
        return jsonify({"error": "Model not trained. Run train.py first"}), 500

    entities = predict(text, ner_model)
    return jsonify({
        "text": text,
        "entities": entities,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
