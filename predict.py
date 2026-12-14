"""
Predict the digit in your own image (photo, scan or drawing in Paint).

Usage:  python predict.py my_digit.png
        python predict.py img1.png img2.jpg ...

The image is converted to MNIST style before prediction:
grayscale -> white digit on black -> cropped -> fitted into 20x20 -> centred in 28x28.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageOps

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from tensorflow import keras

MODEL_PATH = os.path.join("models", "mnist_cnn.keras")


def to_mnist_format(path):
    img = ImageOps.grayscale(Image.open(path))
    arr = np.array(img, dtype=np.float32)

    # MNIST digits are white on black. If the background is light, invert.
    if arr.mean() > 127:
        arr = 255 - arr

    # Remove faint background noise, then crop to the digit itself
    arr[arr < 50] = 0
    ys, xs = np.nonzero(arr)
    if len(xs) == 0:
        raise ValueError(f"No digit found in {path}")
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # Fit the longer side into 20 px, keep aspect ratio, centre in 28x28
    h, w = arr.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    digit = Image.fromarray(arr.astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(digit, ((28 - new_w) // 2, (28 - new_h) // 2))

    return (np.array(canvas, dtype=np.float32) / 255.0)[np.newaxis, ..., np.newaxis]


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    model = keras.models.load_model(MODEL_PATH)
    for path in sys.argv[1:]:
        probs = model.predict(to_mnist_format(path), verbose=0)[0]
        top3 = probs.argsort()[::-1][:3]
        print(f"{path}: predicted digit = {top3[0]}  (confidence {probs[top3[0]]:.1%})")
        print("   runners-up: " + ", ".join(f"{d} ({probs[d]:.1%})" for d in top3[1:]))


if __name__ == "__main__":
    main()
