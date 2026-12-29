# Named Entity Recognition (NER)

Hi, I am Bhukya Hemanth, B.Tech Mechanical student at IIT (ISM) Dhanbad.
I am learning ML/NLP side by side, so I made this small project to
understand how NER works and how to connect a model with a web app.

In this app you type a sentence, and it finds person names, company
names, places and dates in that sentence and highlights them.

Example:

> Rahul Sharma works at Google in Bangalore.

It will find Rahul Sharma = PERSON, Google = ORG, Bangalore = LOC.

## Why I built this

I was reading about NLP and I wanted to try one full small project
myself - data, training, checking score, API, and frontend. Not only
model in a notebook. So I picked NER because idea is easy to understand
but still there are many small things to learn in it, like BIO tags
and features.

## How it works (in my words)

- Model is logistic regression from scikit-learn. I did not use deep
  learning because my data is very small.
- Model checks every word one by one and predicts a BIO tag for it,
  like `B-PERSON`, `I-PERSON`, `B-ORG`, `B-LOC` or `O` (normal word).
- For every word I give some features to the model - first letter
  capital or not, word shape (`Rahul` -> `Xxxxx`), first 3 and last 3
  letters, previous word, next word, and position in sentence.
  Previous word helps a lot. After "works at" mostly company name
  comes, after "in" mostly place name comes.
- Dates I am finding with regex rule, like `28 December 2026`.
  Date pattern is fixed, so rule works better than ML for that.
- Training data is made by me only. 164 sentences, I wrote some
  templates and filled different names, companies and places.
  It is in `backend/data/sample_data.py`. This is not a big real
  dataset like CoNLL-2003, please don't think that.

Full flow is like this:
data -> features -> training -> checking score -> Flask API -> React frontend

## My result

I split data 80% train and 20% test. Train sentences 131, test
sentences 33.

| Metric | Score |
|---|---|
| Entity precision | 1.0000 |
| Entity recall | 1.0000 |
| Entity F1 | 1.0000 |

Score is looking perfect but honestly it is because test sentences
are from same templates which I used for training. So model has seen
similar type sentences already. On real news text or social media
text score will be much less than this. I am writing this clearly
because I don't want to show fake type big accuracy.

I also tried some new names manually which were not in training,
like "Sanjay Verma works at Freshworks in Coimbatore", and it gave
PERSON / ORG / LOC correctly. I think because model is learning
context words like "works at" and "in", not only memorising names.

## Tech I used

- Backend - Python, Flask, scikit-learn
- Frontend - React + Vite
- Model - logistic regression on word features + regex for dates

## How to run

First backend. Open terminal:

```bash
cd backend
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train.py               # trains model and saves model.pkl
python app.py                 # API starts on http://localhost:5000
```

Note - you have to run `train.py` first one time, otherwise model
file will not be there and API will give error.

Then frontend, in second terminal:

```bash
cd frontend
npm install
npm run dev                   # open http://localhost:5173
```

Now type any sentence and click Find Entities.

## API

| Endpoint | Method | What it does |
|---|---|---|
| `/health` | GET | backend and model is loaded or not |
| `/labels` | GET | list of labels |
| `/examples` | GET | sample sentences |
| `/predict` | POST | send `{"text": "..."}`, it returns entities |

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

Frontend uses start and end to highlight that part in colour.

## Folder structure

```
backend/
  app.py            Flask API
  ner.py            tokenizing, features, prediction - main logic
  train.py          training and checking score
  data/
    sample_data.py  my hand-made training sentences
frontend/
  src/App.jsx       single page UI
tests/
  test_ner.py       small tests
docs/
  INTERVIEW_GUIDE.md  my notes to explain this project
```

## Tests

```bash
python tests/test_ner.py
```

## Limitations (I know these)

- Training data is very small and hand-made by me, so it works best
  only on simple sentences like my training examples.
- If name is in lowercase like "rahul works at google", model may
  miss it because capital letter is one strong feature.
- Spelling mistakes and complex real-world sentences will also fail
  many times.
- Only 4 labels - PERSON, ORG, LOC, DATE.

## What I learned

- How BIO tagging works in NER
- How to convert words into features for ML model
- Precision, recall and F1 at entity level (full name should match,
  only one word matching is not enough)
- How to connect Python model with React using Flask API

## Future ideas

- Train on real dataset like CoNLL-2003
- Add more labels like MONEY, PRODUCT
- Try CRF or BERT type model after learning more
