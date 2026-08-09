"""Train a small LSTM to predict the next word in a text prefix."""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


CORPUS = """deep learning is powerful
deep learning is useful
machine learning is powerful"""
RANDOM_SEED = 42


def create_training_data(tokenizer: Tokenizer) -> tuple[np.ndarray, np.ndarray, int]:
    """Create padded N-gram inputs and one-hot encoded next-word targets."""

    sequences: list[list[int]] = []
    for line in CORPUS.splitlines():
        tokens = tokenizer.texts_to_sequences([line])[0]
        for index in range(1, len(tokens)):
            sequences.append(tokens[: index + 1])

    maximum_length = max(len(sequence) for sequence in sequences)
    padded = pad_sequences(sequences, maxlen=maximum_length, padding="pre")
    features = padded[:, :-1]
    labels = tf.keras.utils.to_categorical(
        padded[:, -1],
        num_classes=len(tokenizer.word_index) + 1,
    )
    return features, labels, maximum_length


def main() -> None:
    """Train the language model and predict the requested next word."""

    tf.keras.utils.set_random_seed(RANDOM_SEED)
    tf.config.experimental.enable_op_determinism()

    tokenizer = Tokenizer()
    tokenizer.fit_on_texts([CORPUS])
    vocabulary_size = len(tokenizer.word_index) + 1
    features, labels, maximum_length = create_training_data(tokenizer)

    model = Sequential(
        [
            Embedding(input_dim=vocabulary_size, output_dim=10),
            LSTM(units=64),
            Dense(units=vocabulary_size, activation="softmax"),
        ],
        name="next_word_lstm",
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    history = model.fit(features, labels, epochs=150, verbose=0)

    input_text = "deep learning is"
    input_tokens = tokenizer.texts_to_sequences([input_text])[0]
    input_tokens = pad_sequences(
        [input_tokens],
        maxlen=maximum_length - 1,
        padding="pre",
    )
    probabilities = model.predict(input_tokens, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))
    index_to_word = {
        index: word for word, index in tokenizer.word_index.items()
    }
    predicted_word = index_to_word[predicted_index]

    print(f"Training accuracy: {history.history['accuracy'][-1] * 100:.2f}%")
    print(f"Input text: '{input_text} ___'")
    print(f"Predicted next word: '{predicted_word}'")
    print("Prediction probabilities:")
    for index in np.argsort(probabilities)[::-1]:
        if index in index_to_word:
            print(f"  {index_to_word[index]}: {probabilities[index] * 100:.2f}%")


if __name__ == "__main__":
    main()

