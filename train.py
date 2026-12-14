"""
Handwritten Digit Recognizer - CNN trained on MNIST.

Run:  python train.py            (defaults: 8 epochs, batch size 128)
      python train.py --epochs 3 (quicker run)

Outputs:
  models/mnist_cnn.keras        trained model
  results/training_curves.png   accuracy and loss per epoch
  results/confusion_matrix.png  where the model gets confused
  results/sample_predictions.png
  results/misclassified.png
  results/metrics.json
"""
import argparse
import gzip
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

DATA_DIR = "data"
MODEL_DIR = "models"
RESULTS_DIR = "results"
SEED = 42


# ---------- 1. Load data ----------
def read_idx_images(path):
    """Read MNIST images from the original IDX (.gz) format."""
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    return data.reshape(-1, 28, 28)


def read_idx_labels(path):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=8)


def load_mnist():
    x_train = read_idx_images(os.path.join(DATA_DIR, "train-images-idx3-ubyte.gz"))
    y_train = read_idx_labels(os.path.join(DATA_DIR, "train-labels-idx1-ubyte.gz"))
    x_test = read_idx_images(os.path.join(DATA_DIR, "t10k-images-idx3-ubyte.gz"))
    y_test = read_idx_labels(os.path.join(DATA_DIR, "t10k-labels-idx1-ubyte.gz"))
    return (x_train, y_train), (x_test, y_test)


def preprocess(x):
    """Scale pixels to 0-1 and add the channel dimension CNNs expect."""
    return (x.astype("float32") / 255.0)[..., np.newaxis]


# ---------- 2. Build the CNN ----------
def build_model():
    model = keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            # Light augmentation so the model copes with off-centre / tilted digits
            layers.RandomRotation(0.05),
            layers.RandomTranslation(0.08, 0.08),
            # Block 1: learn edges and strokes
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.25),
            # Block 2: learn loops, corners and digit parts
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.25),
            # Classifier head
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(10, activation="softmax"),
        ],
        name="mnist_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ---------- 3. Plots ----------
def plot_history(history):
    h = history.history
    epochs = range(1, len(h["accuracy"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(epochs, h["accuracy"], "o-", label="train")
    ax[0].plot(epochs, h["val_accuracy"], "o-", label="validation")
    ax[0].set_title("Accuracy")
    ax[1].plot(epochs, h["loss"], "o-", label="train")
    ax[1].plot(epochs, h["val_loss"], "o-", label="validation")
    ax[1].set_title("Loss")
    for a in ax:
        a.set_xlabel("Epoch")
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "training_curves.png"), dpi=120)
    plt.close(fig)


def plot_confusion(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("True digit")
    ax.set_title("Confusion matrix (10,000 test images)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=120)
    plt.close(fig)


def plot_grid(images, true, pred, conf, title, filename):
    n = len(images)
    cols = 8
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.8))
    for i, ax in enumerate(np.array(axes).ravel()):
        ax.axis("off")
        if i < n:
            ax.imshow(images[i], cmap="gray")
            color = "green" if true[i] == pred[i] else "red"
            ax.set_title(f"pred {pred[i]} ({conf[i]:.0%})\ntrue {true[i]}",
                         fontsize=8, color=color)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, filename), dpi=120)
    plt.close(fig)


# ---------- 4. Main ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    tf.random.set_seed(SEED)
    np.random.seed(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    (x_train, y_train), (x_test, y_test) = load_mnist()
    print(f"Train: {x_train.shape}, Test: {x_test.shape}")
    x_train_p, x_test_p = preprocess(x_train), preprocess(x_test)

    model = build_model()
    model.summary()

    callbacks = [
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                      restore_best_weights=True),
    ]
    history = model.fit(
        x_train_p, y_train,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test_p, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f}  |  Test loss: {test_loss:.4f}")

    probs = model.predict(x_test_p, verbose=0)
    y_pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    report = classification_report(y_test, y_pred, digits=4, output_dict=True)
    print(classification_report(y_test, y_pred, digits=4))

    model.save(os.path.join(MODEL_DIR, "mnist_cnn.keras"))

    plot_history(history)
    plot_confusion(y_test, y_pred)
    plot_grid(x_test[:32], y_test[:32], y_pred[:32], conf[:32],
              "Sample predictions on test images", "sample_predictions.png")
    wrong = np.where(y_pred != y_test)[0][:32]
    plot_grid(x_test[wrong], y_test[wrong], y_pred[wrong], conf[wrong],
              f"Misclassified examples ({(y_pred != y_test).sum()} of 10,000)",
              "misclassified.png")

    metrics = {
        "test_accuracy": round(float(test_acc), 4),
        "test_loss": round(float(test_loss), 4),
        "misclassified": int((y_pred != y_test).sum()),
        "epochs_trained": len(history.history["accuracy"]),
        "per_digit_f1": {str(d): round(report[str(d)]["f1-score"], 4) for d in range(10)},
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved model to models/ and charts to results/")


if __name__ == "__main__":
    main()
