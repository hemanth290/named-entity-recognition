# Interview Guide — Named Entity Recognition

Simple English notes to explain this project in an interview.

## 1-minute intro

"Sir, I built a Named Entity Recognition web app. User types a
sentence, and my app finds person names, company names, places and
dates in that sentence and highlights them. Backend is Flask with a
scikit-learn logistic regression model. Frontend is React. I trained
the model on a small hand-made dataset using BIO tags and token
features like capital letters and previous/next words. Dates are
found using a regex rule."

## What is NER?

NER means finding important names in text — who (person), which
company (organisation), where (location), when (date).
Example: "Rahul Sharma works at Google in Bangalore" gives
PERSON = Rahul Sharma, ORG = Google, LOC = Bangalore.

## What are BIO tags?

The model predicts one tag for every word:
- `B-PERSON` = beginning of a person name
- `I-PERSON` = inside/continuing the same name (Sharma)
- `O` = outside, normal word

This helps the model know where one entity ends and next begins.

## Why logistic regression, not deep learning?

My dataset is small, so a simple model is correct choice.
Deep learning needs big data. Logistic regression with good features
learns fast, runs on normal laptop, and I can explain every feature.
In future I can try CRF or BERT with a real dataset.

## Which features did you use?

For each word: is first letter capital, word shape, first 3 and
last 3 letters, previous word, next word, position in sentence.
Previous word is very useful — after "works at" a company usually
comes, after "in" a place usually comes.

## How did you measure score?

I split data 80% train, 20% test. I measured precision, recall and
F1 at entity level, meaning full name must match, not only one word.
Score was 1.0 on my test set, but I will honestly say data is small
and hand-made, so test sentences are similar to training. On real
text score will be lower. Interviewers respect honesty here.

## How does frontend talk to backend?

React sends the sentence to Flask `/predict` API as JSON.
Flask returns entities with text, label, start and end position.
React uses start/end to highlight those parts in different colours.

## Why regex for dates?

Dates follow fixed patterns like "28 December 2026" or
"28/12/2026". A rule is more reliable than ML for this.
Using rules + ML together is common in real NLP systems.

## Likely questions and short answers

**Q: What if name is in lowercase, like "rahul works at google"?**
A: Model may miss it, because capital letter is a strong feature.
More training data with lowercase examples will improve this.

**Q: How will you improve this project?**
A: Train on CoNLL-2003 real dataset, add more labels like MONEY,
and try CRF or a transformer model like BERT.

**Q: What is precision and recall?**
A: Precision = out of entities I predicted, how many were correct.
Recall = out of real entities, how many I found. F1 is balance
of both.

**Q: Why Flask?**
A: Model is in Python, Flask is simple to make APIs in Python.

## Honest limitations to say yourself

- Small hand-made data, not real-world data
- Only 4 entity types
- Works best on simple, correctly capitalised sentences

Saying limitations yourself shows maturity. Do not claim big
accuracy numbers that you did not measure on real data.
