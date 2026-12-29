# My interview notes - Named Entity Recognition

These are my own notes in simple English, so I can explain this
project properly in interview. I am from Mechanical branch and
learning ML side by side, so I kept answers simple and honest.

## My 1 minute intro

"Sir, I built a Named Entity Recognition web app. User types a
sentence, and my app finds person names, company names, places and
dates in that sentence and highlights them. Backend is Flask with a
scikit-learn logistic regression model. Frontend is React. I trained
the model on a small hand-made dataset using BIO tags and word
features like capital letters and previous/next words. Dates I am
finding using regex rule because date pattern is fixed."

## What is NER?

NER means finding important names in text. Who is the person, which
company, where is the place, when is the date.
Example - "Rahul Sharma works at Google in Bangalore" gives
PERSON = Rahul Sharma, ORG = Google, LOC = Bangalore.

## What are BIO tags?

Model predicts one tag for every word.
- `B-PERSON` = beginning of person name, like Rahul
- `I-PERSON` = continuing same name, like Sharma
- `O` = normal word, not an entity

This is needed because model should know where one name ends and
next name starts. Only PERSON tag for both words is not enough,
two names side by side will get mixed.

## Why logistic regression? Why not deep learning?

My dataset is very small, only 164 sentences made by me. Deep
learning needs big data, it will not learn properly from this much
data. Logistic regression with good features learns fast, runs on
normal laptop, and I can explain every feature I used.
In future if I train on real big dataset, then I can try CRF or BERT.

## Which features did you use?

For each word - first letter capital or not, word shape, first 3
and last 3 letters, previous word, next word, position in sentence.
Previous word is very useful. After "works at" company usually
comes, after "in" place usually comes. Model learns this pattern.

## How did you check score?

I split data 80% train, 20% test. Train 131 sentences, test 33
sentences. I measured precision, recall and F1 at entity level,
means full name should match, not only one word.
Score came 1.0 on my test set, but I will say honestly that data is
small and hand-made, so test sentences are similar to training
sentences. On real text score will be lower. I should not claim
big accuracy which I did not measure on real data.

## How frontend talks to backend?

React sends sentence to Flask `/predict` API in JSON format.
Flask returns entities with text, label, start and end position.
React uses start/end to highlight those parts in different colours.
Frontend is on port 5173, backend on 5000, so I used proxy in Vite
config and CORS in Flask.

## Why regex for dates?

Dates follow fixed pattern like "28 December 2026" or "28/12/2026".
For fixed pattern, rule is more reliable than ML. In real NLP
systems also rules and ML are used together many times.

## Questions they may ask

**Q: What if name is in lowercase, like "rahul works at google"?**
A: Model may miss it, because capital letter is a strong feature
in my model. If I add lowercase examples in training data, it will
improve.

**Q: How will you improve this project?**
A: Train on CoNLL-2003 real dataset, add more labels like MONEY,
and try CRF or transformer model like BERT.

**Q: What is precision and recall?**
A: Precision means out of entities I predicted, how many were
correct. Recall means out of real entities, how many I found.
F1 is balance of both.

**Q: Why Flask?**
A: My model is in Python, and Flask is simple for making APIs in
Python. That is the main reason.

**Q: You are from Mechanical, why ML project?**
A: I am interested in software and ML side also, so I am learning
it side by side with my branch subjects. This project I made to
learn full flow, not only theory.

## Limitations I should say myself

- Small hand-made data, not real-world data
- Only 4 entity types - PERSON, ORG, LOC, DATE
- Works best on simple sentences with proper capital letters

Saying limitations myself is better than interviewer finding it.
Honesty is important here.
