# LSTM Next-Word Prediction

An educational language-modeling project that turns a three-sentence corpus
into N-gram training samples and uses an LSTM to predict the next word.

For the prefix `deep learning is`, the corpus contains two valid continuations:
`powerful` and `useful`. The trained, seeded model ranks `powerful` first.

## Run

```bash
python3 -m pip install -r requirements.txt
python3 train.py
```

## Verified result

```text
Training accuracy: 88.89%
Input text: 'deep learning is ___'
Predicted next word: 'powerful'

powerful: 61.99%
useful: 35.92%
```

The small corpus is intentionally ambiguous, so this project is a demonstration
of tokenization, sequence construction, embeddings, and recurrent modeling—not
a production language model.

