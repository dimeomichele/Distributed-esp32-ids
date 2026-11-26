"""
IDS - Model training with TensorFlow/Keras on CICIDS2017
"""

import argparse
from datetime import datetime
import glob
import json
import os
import re

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight


LABEL_COLUMN = "Label"

FEATURE_ORDER = [
    "flow_duration", "packet_count", "bytes_per_sec", "packets_per_sec",
    "pkt_len_mean", "pkt_len_std", "iat_mean", "iat_std",
]

ATTACK_GROUP_MAP = {
    "BENIGN": "BENIGN", "Bot": "Bot", "DDoS": "DDoS",
    "FTP Patator": "Patator", "SSH Patator": "Patator", "PortScan": "PortScan",
    "Web Attack Brute Force": "Web Attack", "Web Attack - Brute Force": "Web Attack",
    "Web Attack XSS": "Web Attack", "Web Attack - XSS": "Web Attack",
    "Web Attack SQL Injection": "Web Attack", "Web Attack - SQL Injection": "Web Attack",
}


def normalize_label(label: str) -> str | float:
    if pd.isna(label):
        return np.nan

    normalized = str(label).strip()

    for bad_char in ["ï¿½", "�", "–", "—", "−"]:
        normalized = normalized.replace(bad_char, "-")

    normalized = normalized.replace("_", " ")
    normalized = re.sub(r"\s*[-–—−]\s*", " - ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    # Avoid returning empty strings or invalid labels
    if not normalized:
        return np.nan

    lower = normalized.lower()

    if "web attack" in lower:
        if "brute" in lower:
            return "Web Attack - Brute Force"
        if "xss" in lower:
            return "Web Attack - XSS"
        if "sql" in lower or "injection" in lower:
            return "Web Attack - SQL Injection"

    return normalized

# build a reduced feature set from the raw CICIDS2017 dataset
def build_reduced_features(df: pd.DataFrame) -> pd.DataFrame:
    required_raw = [
        "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
        "Flow Bytes/s", "Flow Packets/s", "Packet Length Mean",
        "Packet Length Std", "Flow IAT Mean", "Flow IAT Std", LABEL_COLUMN,
    ]
    missing = [col for col in required_raw if col not in df.columns]
    if missing:
        raise KeyError(f"Expected columns not found: {missing}")

    reduced = pd.DataFrame(index=df.index)
    reduced["flow_duration"] = pd.to_numeric(df["Flow Duration"], errors="coerce") / 1_000_000.0
    reduced["packet_count"] = pd.to_numeric(df["Total Fwd Packets"], errors="coerce") + pd.to_numeric(df["Total Backward Packets"], errors="coerce")
    reduced["bytes_per_sec"] = pd.to_numeric(df["Flow Bytes/s"], errors="coerce")
    reduced["packets_per_sec"] = pd.to_numeric(df["Flow Packets/s"], errors="coerce")
    reduced["pkt_len_mean"] = pd.to_numeric(df["Packet Length Mean"], errors="coerce")
    reduced["pkt_len_std"] = pd.to_numeric(df["Packet Length Std"], errors="coerce")
    reduced["iat_mean"] = pd.to_numeric(df["Flow IAT Mean"], errors="coerce")
    reduced["iat_std"] = pd.to_numeric(df["Flow IAT Std"], errors="coerce")
    reduced[LABEL_COLUMN] = df[LABEL_COLUMN].map(normalize_label)
    return reduced

# Load all CSV files in the given directory, reduce features, and return a single DataFrame
def load_and_reduce_dataset(data_dir: str) -> pd.DataFrame:
    csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}.")
    print(f"Found {len(csv_files)} CSV files. Extracting data...")

    frames = []
    for path in csv_files:
        df = pd.read_csv(path, encoding="latin1", low_memory=False)
        df.columns = df.columns.str.strip()
        reduced_df = build_reduced_features(df)
        frames.append(reduced_df)
        print(f"  {os.path.basename(path)}: processed ({len(reduced_df)} rows)")

    full_df = pd.concat(frames, ignore_index=True)
    print(f"Total reduced dataset: {len(full_df)} rows")
    return full_df

# Clean the dataset by removing rows with NaN, infinite values, or duplicates
def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=FEATURE_ORDER + [LABEL_COLUMN])
    df = df.drop_duplicates()
    finite_mask = np.isfinite(df[FEATURE_ORDER].to_numpy(dtype=np.float64)).all(axis=1)
    df = df.loc[finite_mask].copy()
    after = len(df)
    print(f"Cleaning: {before} -> {after} rows ({before - after} removed)")
    return df

# Print the distribution of classes in the given label series
def print_class_distribution(y: pd.Series, title: str) -> None:
    print(f"\n{title}")
    counts = y.value_counts()
    for label, count in counts.items():
        print(f"  {label}: {count} ({count / len(y):.2%})")

# Group rare attack classes into broader categories based on ATTACK_GROUP_MAP
def group_rare_attack_classes(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.copy()
    grouped[LABEL_COLUMN] = grouped[LABEL_COLUMN].map(ATTACK_GROUP_MAP).fillna(grouped[LABEL_COLUMN])
    return grouped

# Build and compile a Keras model with the specified input dimension and number of classes
def build_model(input_dim: int, num_classes: int) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(96, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

# Plot confusion matrices (normalized and absolute counts) and save them to files
def plot_confusion_matrices(y_true, y_pred, labels, output_prefix: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    row_totals = cm.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_pct = np.divide(cm.astype(np.float64), row_totals, out=np.zeros_like(cm, dtype=np.float64), where=row_totals != 0) * 100.0
    cm_pct = np.nan_to_num(cm_pct)

    n_classes = len(labels)
    fig_size = max(9, n_classes * 1.15)
    text_size = 8 if n_classes > 10 else 9

    # 1. Normalized confusion matrix
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Predicted Class", fontsize=13, labelpad=12)
    ax.set_ylabel("Actual Class", fontsize=13, labelpad=12)
    ax.set_title("Normalized Confusion Matrix", fontsize=16, pad=18, fontweight="bold")

    for i in range(n_classes):
        for j in range(n_classes):
            percentage, count = cm_pct[i, j], cm[i, j]
            text_color = "white" if percentage >= 50 else "black"
            ax.text(j, i, f"{percentage:.1f}%\n(n={count:,})", ha="center", va="center", color=text_color, fontsize=text_size)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Percentage of actual class", fontsize=11)
    
    fig.tight_layout()
    normalized_path = f"{output_prefix}_normalized.png"
    fig.savefig(normalized_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Normalized confusion matrix saved to {normalized_path}")

    # 2. Absolute-count confusion matrix
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    max_count = int(cm.max())
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max_count if max_count > 0 else 1)

    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Predicted Class", fontsize=13, labelpad=12)
    ax.set_ylabel("Actual Class", fontsize=13, labelpad=12)
    ax.set_title("Confusion Matrix - Absolute Counts", fontsize=16, pad=18, fontweight="bold")

    for i in range(n_classes):
        for j in range(n_classes):
            count = int(cm[i, j])
            intensity = count / max_count if max_count > 0 else 0
            text_color = "white" if intensity >= 0.5 else "black"
            ax.text(j, i, f"{count:,}", ha="center", va="center", color=text_color, fontsize=text_size, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Number of samples", fontsize=11)
    
    fig.tight_layout()
    counts_path = f"{output_prefix}_counts.png"
    fig.savefig(counts_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Count confusion matrix saved to {counts_path}")

# Plot training curves (loss and accuracy) and save them to a file
def plot_training_curves(history, output_path: str) -> None:
    train_loss = np.asarray(history.history["loss"], dtype=np.float64)
    val_loss = np.asarray(history.history["val_loss"], dtype=np.float64)
    train_accuracy = np.asarray(history.history["accuracy"], dtype=np.float64)
    val_accuracy = np.asarray(history.history["val_accuracy"], dtype=np.float64)
    epochs = np.arange(1, len(train_loss) + 1)
    
    best_epoch_idx = int(np.argmax(val_accuracy))
    best_epoch = best_epoch_idx + 1
    best_val_accuracy = val_accuracy[best_epoch_idx]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 1. Loss Subplot
    axes[0].plot(epochs, train_loss, linewidth=2.5, label="Training Loss", color="#1f77b4")
    axes[0].plot(epochs, val_loss, linewidth=2.5, label="Validation Loss", color="#ff7f0e")
    axes[0].set_title("Model Loss During Training", fontsize=16, pad=15, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=14)
    axes[0].set_ylabel("Loss", fontsize=14)
    axes[0].set_xlim(1, len(epochs))
    axes[0].set_xticks(epochs)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=11, loc="best")
    axes[0].tick_params(axis="both", labelsize=11)

    # 2. Accuracy Subplot
    axes[1].plot(epochs, train_accuracy * 100, linewidth=2.5, label="Training Accuracy", color="#1f77b4")
    axes[1].plot(epochs, val_accuracy * 100, linewidth=2.5, label="Validation Accuracy", color="#ff7f0e")
    axes[1].scatter(best_epoch, best_val_accuracy * 100, s=90, zorder=5, label=f"Best validation: {best_val_accuracy * 100:.2f}% (epoch {best_epoch})", color="#2ca02c")
    axes[1].annotate(f"{best_val_accuracy * 100:.2f}%", xy=(best_epoch, best_val_accuracy * 100), xytext=(10, 12), textcoords="offset points", fontsize=10, fontweight="bold")

    axes[1].set_title("Model Accuracy During Training", fontsize=16, pad=15, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=14)
    axes[1].set_ylabel("Accuracy (%)", fontsize=14)
    axes[1].set_xlim(1, len(epochs))
    axes[1].set_ylim(0, 100)
    axes[1].set_xticks(epochs)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=11, loc="lower right")
    axes[1].tick_params(axis="both", labelsize=11)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Training curves saved to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an IDS model on CICIDS2017")
    parser.add_argument("--dataset", required=True, help="CICIDS2017 CSV directory")
    parser.add_argument("--output", default="model.keras", help="Model output path")
    parser.add_argument("--scaler-output", default=None, help="Scaler output path")
    parser.add_argument("--label-encoder-output", default=None, help="Label encoder output path")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--validation-size", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-samples-per-class", type=int, default=100)
    parser.add_argument("--group-rare-classes", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--checkpoint-dir", default=None)
    args = parser.parse_args()

    if not (0 < args.test_size < 1) or not (0 < args.validation_size < 1) or (args.test_size + args.validation_size >= 1):
        raise ValueError("Split parameters are invalid (must be > 0 and their sum < 1).")

    np.random.seed(args.random_state)
    tf.random.set_seed(args.random_state)

    out_dir = os.path.dirname(args.output) or "."
    scaler_output = args.scaler_output or os.path.join(out_dir, "scaler.joblib")
    label_encoder_output = args.label_encoder_output or os.path.join(out_dir, "label_encoder.joblib")
    checkpoint_dir = args.checkpoint_dir or os.path.join(out_dir, "checkpoints")

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    reduced_df = load_and_reduce_dataset(args.dataset)
    loaded_rows = len(reduced_df)
    reduced_df = clean_dataset(reduced_df)
    cleaned_rows = len(reduced_df)

    print_class_distribution(reduced_df[LABEL_COLUMN], "Original distribution")

    if args.group_rare_classes:
        reduced_df = group_rare_attack_classes(reduced_df)
        print_class_distribution(reduced_df[LABEL_COLUMN], "Distribution after aggregation")

    class_counts = reduced_df[LABEL_COLUMN].value_counts()
    valid_classes = class_counts[class_counts >= args.min_samples_per_class].index
    excluded = sorted(set(class_counts.index) - set(valid_classes))
    excluded_class_counts = {
        str(label): int(class_counts[label]) for label in excluded
    }

    if excluded:
        print(f"\nClasses excluded (< {args.min_samples_per_class} samples): {excluded}")

    reduced_df = reduced_df[reduced_df[LABEL_COLUMN].isin(valid_classes)].copy()

    if reduced_df[LABEL_COLUMN].nunique() < 2:
        raise ValueError("At least two valid classes are required for training.")

    X = reduced_df[FEATURE_ORDER].to_numpy(dtype=np.float32)
    y_raw = reduced_df[LABEL_COLUMN].to_numpy()

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    class_names = label_encoder.classes_

    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=args.test_size, random_state=args.random_state, stratify=y)
    validation_relative = args.validation_size / (1.0 - args.test_size)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=validation_relative, random_state=args.random_state, stratify=y_train_val)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight_dict = {int(c): float(w) for c, w in zip(classes, weights)}
    
    if "BENIGN" in label_encoder.classes_:
        benign_idx = label_encoder.transform(["BENIGN"])[0]
        if benign_idx in class_weight_dict:
            class_weight_dict[int(benign_idx)] *= 3.0
    else:
        print("\n[!] ATTENTION: 'BENIGN' not found in the dataset. Multiplier ignored.")

    checkpoint_path = os.path.join(checkpoint_dir, "best_model.keras")
    model = build_model(input_dim=X_train_scaled.shape[1], num_classes=len(class_names))

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(filepath=checkpoint_path, monitor="val_loss", save_best_only=True, verbose=1),
    ]

    print("\nTraining started...")
    history = model.fit(
        X_train_scaled, y_train,
        validation_data=(X_val_scaled, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=2,
    )

    if os.path.exists(checkpoint_path):
        model = tf.keras.models.load_model(checkpoint_path)

    y_pred = np.argmax(model.predict(X_test_scaled, verbose=0), axis=1)

    report_dict = classification_report(
        y_test, y_pred, target_names=class_names, zero_division=0, output_dict=True
    )
    confusion = confusion_matrix(y_test, y_pred, labels=range(len(class_names)))
    row_totals = confusion.sum(axis=1, keepdims=True)
    confusion_normalized = np.divide(
        confusion.astype(np.float64),
        row_totals,
        out=np.zeros_like(confusion, dtype=np.float64),
        where=row_totals != 0,
    ) * 100.0

    print("\n=== Classification Report ===")
    print(classification_report(
        y_test, y_pred, target_names=class_names, zero_division=0
    ))
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    base_path = os.path.splitext(args.output)[0]

    plot_confusion_matrices(y_test, y_pred, class_names, f"{base_path}_confusion_matrix")
    plot_training_curves(history, f"{base_path}_training_curves.png")

    history_df = pd.DataFrame(history.history)
    history_df.index = np.arange(1, len(history_df) + 1)
    history_path = f"{base_path}_training_history.csv"
    history_df.to_csv(history_path, index_label="epoch")

    best_epoch_idx = int(np.argmin(history.history["val_loss"]))
    input_csv_files = sorted(glob.glob(os.path.join(args.dataset, "*.csv")))
    report = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "dataset": {
            "directory": os.path.abspath(args.dataset),
            "csv_files": [os.path.basename(path) for path in input_csv_files],
            "rows_loaded": loaded_rows,
            "rows_after_cleaning": cleaned_rows,
            "rows_used": len(reduced_df),
            "excluded_classes": excluded_class_counts,
        },
        "configuration": {
            "test_size": args.test_size,
            "validation_size": args.validation_size,
            "random_state": args.random_state,
            "min_samples_per_class": args.min_samples_per_class,
            "group_rare_classes": args.group_rare_classes,
            "requested_epochs": args.epochs,
            "completed_epochs": len(history_df),
            "batch_size": args.batch_size,
            "features": FEATURE_ORDER,
            "classes": [str(label) for label in class_names],
        },
        "split": {
            "train_samples": int(len(y_train)),
            "validation_samples": int(len(y_val)),
            "test_samples": int(len(y_test)),
            "test_class_counts": {
                str(class_names[index]): int(count)
                for index, count in enumerate(np.bincount(y_test, minlength=len(class_names)))
            },
        },
        "best_checkpoint": {
            "selection_metric": "val_loss",
            "epoch": best_epoch_idx + 1,
            "validation_loss": float(history.history["val_loss"][best_epoch_idx]),
            "validation_accuracy": float(
                history.history["val_accuracy"][best_epoch_idx]
            ),
        },
        "test_metrics": {
            "accuracy": float(report_dict["accuracy"]),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "classification_report": report_dict,
            "confusion_matrix_counts": confusion.tolist(),
            "confusion_matrix_normalized_percent": confusion_normalized.round(4).tolist(),
        },
    }
    report_path = f"{base_path}_evaluation.json"
    with open(report_path, "w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2, ensure_ascii=False)
        report_file.write("\n")

    model.save(args.output)
    joblib.dump(scaler, scaler_output)
    joblib.dump(label_encoder, label_encoder_output)

    print(f"Evaluation report saved to: {report_path}")
    print(f"Training history saved to: {history_path}")
    print(f"\nModel saved to: {args.output}")
    print(f"Scaler saved to: {scaler_output}")
    print(f"Label encoder saved to: {label_encoder_output}")


if __name__ == "__main__":
    main()