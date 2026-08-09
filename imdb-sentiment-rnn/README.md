# IMDB Sentiment Classification with SimpleRNN

A binary sentiment classifier trained on the Keras IMDB movie-review dataset.
The model uses an embedding layer, a recurrent layer, and a sigmoid output.

## Architecture

```text
10,000-word vocabulary
        ↓
Embedding (32 dimensions)
        ↓
SimpleRNN (32 units)
        ↓
Dense (1 unit, sigmoid)
```

Reviews are padded or truncated to 500 tokens. The model trains for three
epochs with Adam and binary cross-entropy.

## Run

```bash
python3 -m pip install -r requirements.txt
python3 train.py
```

## Verified result

Using TensorFlow 2.21.0 and random seed 42, the measured full-test-set result
was:

```text
Test loss: 0.4338
Test accuracy: 82.27%
```

Exact metrics may vary slightly across TensorFlow versions and hardware.

