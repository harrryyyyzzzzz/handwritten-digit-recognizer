# ✍️ Handwritten Digit Recognizer — CNN on MNIST

A **Convolutional Neural Network** built with TensorFlow/Keras that recognises handwritten digits (0–9).
It reaches **99.38% accuracy** on the 10,000-image MNIST test set and can predict digits from your own images.

> Built as part of the CodeC Technologies AI/ML internship.

## Results

| Metric | Value |
|---|---|
| Test accuracy | **99.38%** |
| Test loss | 0.0213 |
| Misclassified | 62 / 10,000 |
| Per-digit F1 | 0.991 – 0.997 |
| Parameters | 468K |
| Training | 8 epochs, about 10 min on a laptop CPU |

![Training curves](results/training_curves.png)

Validation accuracy is higher than training accuracy because dropout and data augmentation are switched on during training only. This is expected, and it shows the model is not overfitting.

![Confusion matrix](results/confusion_matrix.png)

### Where it still goes wrong
Most of the 62 errors are digits that a person would also struggle to read: 9s drawn like 4s, open 6s, unusual 2s.

![Misclassified](results/misclassified.png)

## Model architecture

```
Input 28×28×1
 → RandomRotation(±5%) + RandomTranslation(±8%)      # data augmentation
 → [Conv 32 → BatchNorm → Conv 32 → MaxPool → Dropout 0.25]
 → [Conv 64 → BatchNorm → Conv 64 → MaxPool → Dropout 0.25]
 → Flatten → Dense 128 (ReLU) → Dropout 0.4
 → Dense 10 (Softmax)
```

- **Conv layers** learn local patterns: first strokes and edges, then loops and corners.
- **MaxPooling** shrinks the image so later layers see larger parts of the digit.
- **BatchNorm + Dropout + augmentation** reduce overfitting.
- **Optimiser**: Adam (lr 1e-3) with `ReduceLROnPlateau` and `EarlyStopping` (best weights restored).
- 10% of the training set is held out for validation.

## Project structure

```
digit-recognizer/
├── download_data.py        # fetches MNIST (~11 MB) into data/
├── train.py                # trains the CNN, saves the model, charts and metrics
├── predict.py              # predicts digits in your own images
├── models/mnist_cnn.keras  # trained model
├── results/                # charts + metrics.json
├── examples/               # sample hand-drawn digits to try
└── requirements.txt
```

## Run it yourself

```bash
pip install -r requirements.txt
python download_data.py
python train.py                 # optional, a trained model is already in models/

python predict.py examples/digit_7.png
# examples/digit_7.png: predicted digit = 7  (confidence 100.0%)
```

### Try your own handwriting
Write a digit on paper (or draw one in MS Paint), save it as a PNG/JPG and run `python predict.py your_image.png`.
`predict.py` converts the image to MNIST style first: grayscale, white-on-black, cropped to the digit, fitted into 20×20 and centred in a 28×28 frame. This lets it handle real photos and drawings, not just MNIST images.

## Tech stack
Python · TensorFlow / Keras · NumPy · scikit-learn · Matplotlib · Pillow

## Possible improvements
- Add a drawing canvas web app (Streamlit / Gradio) for live prediction
- Extend to letters with the EMNIST dataset
- Convert to TensorFlow Lite for mobile
