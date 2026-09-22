"""
IDS - Model training with TensorFlow/Keras on CICIDS2017
=================================================================

Loads the CICIDS2017 CSV files, selects only the
8 features that the ESP32 can actually compute in promiscuous mode on an
encrypted network, trains a multiclass neural network (MLP) with
TensorFlow/Keras, and saves the model, scaler, and label encoder ready for
the MQTT subscriber.

Usage:
    python train.py --dataset ml/data/ --output ml/model.keras

Requirements:
    pip install pandas scikit-learn tensorflow joblib matplotlib numpy
"""

import argparse
import glob
import os

import joblib
import matplotlib
matplotlib.use("Agg")  # save on file 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

# ---------------------------------------------------------------------------
# Mapping: feature name used by the ESP32 firmware -> original column in the
# CICIDS2017 (CICFlowMeter) CSV. Column names often have a leading space;
# this is handled by stripping column names below.
# ---------------------------------------------------------------------------

LABEL_COLUMN = "Label"

# Must match EXACTLY the order used in ids_mqtt_subscriber.py
FEATURE_ORDER = [
    "flow_duration",
    "packet_count",
    "bytes_per_sec",
    "packets_per_sec",
    "pkt_len_mean",
    "pkt_len_std",
    "iat_mean",
    "iat_std",
]


def load_dataset(data_dir: str) -> pd.DataFrame:
    """Load and concatenate all CICIDS2017 CSV files in the directory."""
    csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {data_dir}. "
            "Download MachineLearningCSV.zip from unb.ca/cic/datasets/ids-2017.html "
            "and extract the CSV files into this directory."
        )

    print(f"Found {len(csv_files)} CSV files, loading them...")
    frames = []
    for f in csv_files:
        df = pd.read_csv(f, encoding="latin1", low_memory=False)
        df.columns = df.columns.str.strip()  # remove leading/trailing spaces
        frames.append(df)
        print(f"  {os.path.basename(f)}: {len(df)} rows")

    full_df = pd.concat(frames, ignore_index=True)
    print(f"Total: {len(full_df)} rows")
    return full_df


def build_reduced_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select and rename columns, compute packet_count as the sum of forward
    and backward packets, and convert flow_duration to seconds."""
    required_raw = [
        "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
        "Flow Bytes/s", "Flow Packets/s", "Packet Length Mean",
        "Packet Length Std", "Flow IAT Mean", "Flow IAT Std", LABEL_COLUMN,
    ]
    missing = [c for c in required_raw if c not in df.columns]
    if missing:
        raise KeyError(f"Expected columns not found in CSV: {missing}")

    reduced = pd.DataFrame()

    # CICFlowMeter expresses duration in microseconds, while the ESP32
    # firmware publishes duration in seconds -> convert for consistency.
    reduced["flow_duration"] = df["Flow Duration"] / 1_000_000.0
    reduced["packet_count"] = df["Total Fwd Packets"] + df["Total Backward Packets"]
    reduced["bytes_per_sec"] = df["Flow Bytes/s"]
    reduced["packets_per_sec"] = df["Flow Packets/s"]
    reduced["pkt_len_mean"] = df["Packet Length Mean"]
    reduced["pkt_len_std"] = df["Packet Length Std"]
    reduced["iat_mean"] = df["Flow IAT Mean"]
    reduced["iat_std"] = df["Flow IAT Std"]

    reduced["Label"] = df[LABEL_COLUMN].str.strip()

    """ 
    Known encoding issue in the original CICIDS2017 CSV: some "Web Attack"
    labels contain a corrupted character instead of the dash. Normalize them
    here to avoid inconsistent labels in plots and reports.
    """
    reduced["Label"] = reduced["Label"].str.replace(
        r"Web Attack.*Brute Force", "Web Attack - Brute Force", regex=True
    )
    reduced["Label"] = reduced["Label"].str.replace(
        r"Web Attack.*XSS", "Web Attack - XSS", regex=True
    )
    reduced["Label"] = reduced["Label"].str.replace(
        r"Web Attack.*Sql Injection", "Web Attack - SQL Injection", regex=True
    )

    return reduced


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Remove NaN values, infinities, and duplicates common in CICIDS2017."""
    before = len(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    df = df.drop_duplicates()
    after = len(df)
    print(f"Data cleaning: {before} -> {after} rows ({before - after} removed)")
    return df


def print_class_distribution(y: pd.Series, title: str):
    print(f"\n{title}")
    counts = y.value_counts()
    for label, count in counts.items():
        print(f"  {label}: {count} ({count / len(y):.2%})")


def build_model(input_dim: int, num_classes: int) -> tf.keras.Model:
    """Simple MLP with two dense hidden layers, suitable for 8 tabular features.
    With so few input features, a deeper network tends to overfit without
    meaningful accuracy gains."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_confusion_matrix(y_true, y_pred, labels, output_path: str):
    """Row-normalized matrix (percentage of each actual class), rather than
    raw counts. With such imbalanced classes (BENIGN has many more examples
    than rare classes), absolute counts make cells outside BENIGN unreadable.
    Row normalization shows the percentage of correct and incorrect
    predictions for each actual class, which is standard for imbalanced data."""
    cm_counts = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    with np.errstate(invalid="ignore", divide="ignore"):
        cm_pct = cm_counts.astype(float) / cm_counts.sum(axis=1, keepdims=True) * 100
    cm_pct = np.nan_to_num(cm_pct)  # classes absent from the test set -> 0

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.9), max(6, len(labels) * 0.8)))
    im = ax.imshow(cm_pct, cmap="Greens", vmin=0, vmax=100)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (% per actual class)")

    for i in range(len(labels)):
        for j in range(len(labels)):
            # Show both the percentage and absolute count so the number of
            # actual examples is not lost.
            text = f"{cm_pct[i, j]:.1f}%\n({cm_counts[i, j]})"
            ax.text(j, i, text, ha="center", va="center",
                     color="white" if cm_pct[i, j] > 50 else "black", fontsize=7)

    fig.colorbar(im, label="% of actual class")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Train an IDS model with TensorFlow/Keras on CICIDS2017")
    parser.add_argument("--dataset", required=True, help="Directory containing the CICIDS2017 CSV files")
    parser.add_argument("--output", default="model.keras", help="Model output path (.keras)")
    parser.add_argument("--scaler-output", default=None, help="Scaler output path")
    parser.add_argument("--label-encoder-output", default=None, help="Label encoder output path")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-samples-per-class", type=int, default=50,
                         help="Exclude classes with fewer samples than this value")
    parser.add_argument("--checkpoint-dir", default=None,
                         help="Directory for model checkpoints (default: next to --output)")
    args = parser.parse_args()

    out_dir = os.path.dirname(args.output) or "."
    scaler_output = args.scaler_output or os.path.join(out_dir, "scaler.joblib")
    label_encoder_output = args.label_encoder_output or os.path.join(out_dir, "label_encoder.joblib")
    checkpoint_dir = args.checkpoint_dir or os.path.join(out_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # -- Load and prepare data --------------------------------------------
    raw_df = load_dataset(args.dataset)
    reduced_df = build_reduced_features(raw_df)
    reduced_df = clean_dataset(reduced_df)

    print_class_distribution(reduced_df["Label"], "Class distribution (before filtering)")

    class_counts = reduced_df["Label"].value_counts()
    valid_classes = class_counts[class_counts >= args.min_samples_per_class].index
    excluded = set(class_counts.index) - set(valid_classes)
    if excluded:
        print(f"\nClasses excluded due to insufficient samples (< {args.min_samples_per_class}): {excluded}")
    reduced_df = reduced_df[reduced_df["Label"].isin(valid_classes)]

    X = reduced_df[FEATURE_ORDER].values
    y_raw = reduced_df["Label"].values

    # -- Encode labels -------------------------------------------------
    # Keras requires numeric targets, not strings: LabelEncoder maps each
    # class to an integer and must be saved to decode predictions during
    # inference (the subscriber uses inverse_transform).
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    class_names = label_encoder.classes_
    print(f"\nEncoded classes: {dict(enumerate(class_names))}")

    # -- Split train/test -------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    # -- Normalization ---------------------------------------------------
    # Unlike a Random Forest, a neural network is sensitive to feature scale:
    # without normalization, the optimizer may converge poorly or not at all.
    # The scaler must be fit ONLY on the training set.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # -- Class weights (equivalent to sklearn's class_weight="balanced") --
    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight_dict = dict(enumerate(weights))
    print("\nClass weights:", class_weight_dict)

    # -- Build and train the model ----------------------------------------
    model = build_model(input_dim=X_train_scaled.shape[1], num_classes=len(class_names))
    model.summary()

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )

    """
    Explicit disk checkpoint: unlike EarlyStopping, which keeps the best
    weights only in memory until training ends, this saves the model each
    time val_loss improves. The best result remains recoverable if training
    is interrupted by a crash or accidental closure.
    checkpoint_path = os.path.join(checkpoint_dir, "best_model.keras") 
    """
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )

    print("\nTraining in progress...")
    history = model.fit(
        X_train_scaled, y_train,
        validation_data=(X_test_scaled, y_test),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight_dict,
        callbacks=[early_stop, checkpoint],
        verbose=2,
    )

    # Evaluation
    y_pred_proba = model.predict(X_test_scaled)
    y_pred = np.argmax(y_pred_proba, axis=1)

    print("\n=== Classification report ===")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    cm_path = os.path.splitext(args.output)[0] + "_confusion_matrix.png"
    plot_confusion_matrix(y_test, y_pred, class_names, cm_path)

    # Training curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(history.history["accuracy"], label="train")
    axes[1].plot(history.history["val_accuracy"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    curves_path = os.path.splitext(args.output)[0] + "_training_curves.png"
    fig.savefig(curves_path, dpi=150)
    plt.close(fig)
    print(f"Training curves saved to {curves_path}")

    # Save artifacts
    os.makedirs(out_dir, exist_ok=True)
    model.save(args.output)
    joblib.dump(scaler, scaler_output)
    joblib.dump(label_encoder, label_encoder_output)
    print(f"\nModel saved to {args.output}")
    print(f"Best-epoch checkpoint also saved to {checkpoint_path}")
    print(f"Scaler saved to {scaler_output}")
    print(f"Label encoder saved to {label_encoder_output}")


if __name__ == "__main__":
    main()