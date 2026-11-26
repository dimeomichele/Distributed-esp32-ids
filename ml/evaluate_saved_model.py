import os
import sys
import glob
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as training

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
MODEL_PATH = os.path.join(BASE, "model.keras")
SCALER_PATH = os.path.join(BASE, "scaler.joblib")
ENCODER_PATH = os.path.join(BASE, "label_encoder.joblib")

# Reproduce the data preprocessing used during training.
df = training.load_and_reduce_dataset(DATA_DIR)
df = training.clean_dataset(df)

# Class aggregation was disabled by default during training.
# Keep it disabled when reconstructing the dataset.
min_samples = 100
counts = df[training.LABEL_COLUMN].value_counts()
valid_classes = counts[counts >= min_samples].index
df = df[df[training.LABEL_COLUMN].isin(valid_classes)].copy()

X = df[training.FEATURE_ORDER].to_numpy(dtype=np.float32)
y_raw = df[training.LABEL_COLUMN].to_numpy()

# Verify that the reconstructed classes match the saved label encoder.
encoder = joblib.load(ENCODER_PATH)
saved_classes = list(encoder.classes_)
current_classes = sorted(pd.unique(y_raw).tolist())

if current_classes != saved_classes:
    raise RuntimeError(
        "Le classi ricostruite non coincidono con label_encoder.joblib.\n"
        f"Salvate: {saved_classes}\nRicostruite: {current_classes}"
    )

y = encoder.transform(y_raw)

# Reconstruct the split using train.py's default parameters.
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Apply the saved scaler to the reconstructed split; this does not refit it.
scaler = joblib.load(SCALER_PATH)
X_train_scaled = scaler.transform(X_train_val).astype(np.float32)
X_test_scaled = scaler.transform(X_test).astype(np.float32)

model = tf.keras.models.load_model(MODEL_PATH)
y_pred = np.argmax(model.predict(X_test_scaled, verbose=0), axis=1)

print("\n=== Risultati sul test set ricostruito ===")
print("Campioni test:", len(y_test))
print("Accuracy:", f"{accuracy_score(y_test, y_pred):.4f}")
print("Macro F1:", f"{f1_score(y_test, y_pred, average='macro', zero_division=0):.4f}")
print("Weighted F1:", f"{f1_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
print("\n=== Classification report ===")
print(classification_report(
    y_test, y_pred, labels=np.arange(len(saved_classes)),
    target_names=saved_classes, zero_division=0
))
print("=== Matrice di confusione (conteggi) ===")
print(confusion_matrix(y_test, y_pred, labels=np.arange(len(saved_classes))))


# Save the reconstructed confusion matrix to a separate file.
cm = confusion_matrix(y_test, y_pred, labels=np.arange(len(saved_classes)))

comparison_path = os.path.join(BASE, "comparison_confusion_matrix.csv")
pd.DataFrame(
    cm,
    index=saved_classes,
    columns=saved_classes
).to_csv(comparison_path, encoding="utf-8-sig")

print(f"\nConfusion matrix saved in: {comparison_path}")
