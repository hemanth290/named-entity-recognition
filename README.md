# Named Entity Recognition (NER)

A small web app that finds **person names, companies, places and dates**
in a sentence and highlights them in different colours.

Example:

> **Rahul Sharma** (PERSON) works at **Google** (ORG) in **Bangalore** (LOC).

Built by Bhukya Hemanth, B.Tech student at IIT (ISM) Dhanbad,
to learn how NLP models are trained and connected to a web app.

## How it works

- The model is a **logistic regression** classifier from scikit-learn.
- It looks at each word one by one and predicts a BIO tag
  (`B-PERSON`, `I-PERSON`, `B-ORG`, `B-LOC`, `O`, etc.).
- Features used for each word: capital letter or not, word shape
  (`Rahul` -> `Xxxxx`), first/last 3 letters, previous word,
  next word, and position in the sentence.
- Dates like `28 December 2026` are found with a simple regex rule,
  because dates follow a fixed pattern.
- Training data is a small hand-made set of 164 sentences
  (`backend/data/sample_data.py`). It is **not** a big real dataset
  like CoNLL-2003. This project is for learning the full pipeline:
  data -> features -> training -> evaluation -> API -> frontend.

## Results (honest)

Trained on 131 sentences, tested on 33 held-out sentences:

| Metric | Score |
|---|---|
| Entity precision | 1.0000 |
| Entity recall | 1.0000 |
| Entity F1 | 1.0000 |

Please read this correctly: the score is perfect because the test
sentences come from the same small hand-made templates as training.
On real news or social media text, the score will be much lower.
The model was also checked manually on unseen names like
"Sanjay Verma works at Freshworks in Coimbatore" and it predicted
PERSON / ORG / LOC correctly, because it uses context words like
"works at" and "in", not only memorised names.

## Tech used

- **Backend:** Python, Flask, scikit-learn
- **Frontend:** React + Vite
- **Model:** Logistic regression on token features + regex for dates

## Run locally

Backend:

```bash
cd backend
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train.py               # trains model, prints score, saves model.pkl
python app.py                 # API on http://localhost:5000
```

Frontend (in a second terminal):

```bash
cd frontend
npm install
npm run dev                   # open http://localhost:5173
```

## API

| Endpoint | Method | What it does |
|---|---|---|
| `/health` | GET | Check backend and model status |
| `/labels` | GET | List of entity labels |
| `/examples` | GET | Sample sentences |
| `/predict` | POST | Send `{"text": "..."}`, get entities with label, start, end |

Example response:

```json
{
  "text": "Rahul Sharma works at Google in Bangalore.",
  "entities": [
    {"text": "Rahul Sharma", "label": "PERSON", "start": 0, "end": 12},
    {"text": "Google", "label": "ORG", "start": 22, "end": 28},
    {"text": "Bangalore", "label": "LOC", "start": 32, "end": 41}
  ]
}
```

## Folder structure

```
backend/
  app.py            Flask API
  ner.py            tokenizing, features, prediction
  train.py          training + evaluation
  data/
    sample_data.py  hand-made training sentences
frontend/
  src/App.jsx       single page UI with highlighting
tests/
  test_ner.py       simple tests
docs/
  INTERVIEW_GUIDE.md
```

## Tests

```bash
python tests/test_ner.py
```

## Limitations

- Training data is very small and hand-made, so the model works best
  on simple sentences like the training examples.
- It may fail on lowercase names, spelling mistakes, or complex
  real-world text.
- Only 4 labels: PERSON, ORG, LOC, DATE.
- Next improvement would be training on a real dataset like
  CoNLL-2003, or using a CRF / transformer model.

## What I learned

- How BIO tagging works in NER
- How to convert words into features for a machine learning model
- How to measure precision, recall and F1 at entity level
- How to connect a Python ML model to a React frontend using Flask API
