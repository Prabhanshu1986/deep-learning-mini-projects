"""Classify handwritten MNIST digits with a regularized MLP."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Flatten, Input
from tensorflow.keras.models import Sequential


RANDOM_SEED = 42
MAXIMUM_EPOCHS = 15
BATCH_SIZE = 64


def build_model() -> Sequential:
    """Return a two-hidden-layer MLP for ten-class classification."""

    model = Sequential(
        [
            Input(shape=(28, 28)),
            Flatten(),
            Dense(units=128, activation="relu"),
            BatchNormalization(),
            Dropout(rate=0.2),
            Dense(units=64, activation="relu"),
            BatchNormalization(),
            Dropout(rate=0.2),
            Dense(units=10, activation="softmax"),
        ],
        name="mnist_mlp",
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    """Train the model with early stopping and report final metrics."""

    tf.keras.utils.set_random_seed(RANDOM_SEED)
    tf.config.experimental.enable_op_determinism()

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    model = build_model()
    model.summary()
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    )
    history = model.fit(
        x_train,
        y_train,
        epochs=MAXIMUM_EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.2,
        callbacks=[early_stopping],
        verbose=2,
    )
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)

    epochs_completed = len(history.history["accuracy"])
    best_epoch = history.history["val_loss"].index(
        min(history.history["val_loss"])
    ) + 1
    training_accuracy = history.history["accuracy"][-1]
    validation_accuracy = history.history["val_accuracy"][-1]

    print(f"Epochs completed: {epochs_completed}")
    print(f"Best epoch: {best_epoch}")
    print(f"Training accuracy: {training_accuracy * 100:.2f}%")
    print(f"Validation accuracy: {validation_accuracy * 100:.2f}%")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test loss: {test_loss:.4f}")


if __name__ == "__main__":
    main()

