# Deep Learning Mini Projects

Three compact, reproducible TensorFlow/Keras projects covering natural-language
processing, language modeling, and image classification.

## Projects

| Project | Architecture | Verified result |
|---|---|---|
| [IMDB Sentiment Classification](imdb-sentiment-rnn/) | Embedding + SimpleRNN + sigmoid output | 82.27% test accuracy |
| [LSTM Next-Word Prediction](lstm-next-word-prediction/) | Embedding + LSTM + softmax output | Predicts `powerful` for `deep learning is` |
| [MNIST Digit Classification](mnist-mlp-classification/) | Two-layer MLP with batch normalization and dropout | 97.58% test accuracy |

Each folder contains its own source code, dependency list, run instructions,
and verified output. The implementations use fixed random seeds and enable
deterministic TensorFlow operations where supported.

## Quick start

Choose a project and install its dependencies:

```bash
cd imdb-sentiment-rnn
python3 -m pip install -r requirements.txt
python3 train.py
```

The IMDB and MNIST datasets are downloaded automatically by Keras on the first
run.

## License

This repository is available under the [MIT License](LICENSE).

