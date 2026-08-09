# MNIST Classification with a Regularized MLP

A fully connected neural network for handwritten digit classification. The
model uses two ReLU hidden layers, batch normalization, dropout, and validation
loss-based early stopping.

## Architecture

```text
28 x 28 image
    ↓
Flatten (784 features)
    ↓
Dense 128 → BatchNorm → Dropout 0.2
    ↓
Dense 64 → BatchNorm → Dropout 0.2
    ↓
Dense 10 (softmax)
```

## Run

```bash
python3 -m pip install -r requirements.txt
python3 train.py
```

## Verified result

```text
Epochs completed: 15
Best epoch: 13
Training accuracy: 98.32%
Validation accuracy: 97.90%
Test accuracy: 97.58%
Test loss: 0.0829
```

These values were reproduced with TensorFlow 2.21. Results can vary slightly by
TensorFlow version and hardware. The implementation uses random seed 42 and
deterministic operations where supported.
