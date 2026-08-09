"""Classify IMDB movie-review sentiment with a SimpleRNN."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.layers import Dense, Embedding, SimpleRNN
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences


VOCABULARY_SIZE = 10_000
SEQUENCE_LENGTH = 500
RANDOM_SEED = 42


def build_model() -> Sequential:
    """Return the Embedding + SimpleRNN binary classifier."""

    model = Sequential(
        [
            Embedding(input_dim=VOCABULARY_SIZE, output_dim=32),
            SimpleRNN(units=32),
            Dense(units=1, activation="sigmoid"),
        ],
        name="imdb_simple_rnn",
    )
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    """Load the data, train the model, and report test performance."""

    tf.keras.utils.set_random_seed(RANDOM_SEED)
    tf.config.experimental.enable_op_determinism()

    (x_train, y_train), (x_test, y_test) = imdb.load_data(
        num_words=VOCABULARY_SIZE
    )
    x_train = pad_sequences(
        x_train,
        maxlen=SEQUENCE_LENGTH,
        padding="pre",
        truncating="pre",
    )
    x_test = pad_sequences(
        x_test,
        maxlen=SEQUENCE_LENGTH,
        padding="pre",
        truncating="pre",
    )

    model = build_model()
    model.fit(
        x_train,
        y_train,
        epochs=3,
        batch_size=64,
        validation_split=0.2,
        verbose=2,
    )
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)

    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")


if __name__ == "__main__":
    main()

