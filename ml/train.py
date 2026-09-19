"""

IDS - Training on CICIDS2017 (reduced feature set for ESP32)

"""

import argparse
import glob
import os
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # save on file, no GUI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = PROJECT_ROOT / "ml"


def resolve_path(path_value: str | os.PathLike | None, fallback: str | Path) -> Path:
    """Resolve relative paths against the working directory, then project root as fallback."""
    if path_value is None:
        return Path(fallback)

    candidate = Path(path_value)
    if candidate.is_absolute():
        return candidate

    if candidate.exists():
        return candidate

    project_candidate = PROJECT_ROOT / candidate
    if project_candidate.exists():
        return project_candidate

    return candidate


def ensure_parent_dir(path: str | os.PathLike) -> Path:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved

# ---------------------------------------------------------------------------
# Mapping: feature name used by the ESP32 firmware -> original column in the
# CICIDS2017 CSV (CICFlowMeter). Original names often have a leading space;
# that is handled by stripping column names below.
# ---------------------------------------------------------------------------

FEATURE_MAPPING = {
    "flow_duration": "Flow Duration",       # expressed in microseconds in the original CSV, ESP32 publishes it in seconds
    "packet_count": None,                   # Fwd + Bwd packets
    "bytes_per_sec": "Flow Bytes/s",
    "packets_per_sec": "Flow Packets/s",
    "pkt_len_mean": "Packet Length Mean",
    "pkt_len_std": "Packet Length Std",
    "iat_mean": "Flow IAT Mean",
    "iat_std": "Flow IAT Std",
}

LABEL_COLUMN = "Label"

# Should be identical to the order used in ids_mqtt_subscriber.py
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


def load_dataset(data_dir: str | os.PathLike) -> pd.DataFrame:
    """Loads and concatenates all CICIDS2017 CSV files in the folder."""
    data_path = resolve_path(data_dir, ML_DIR)
    csv_files = sorted(data_path.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {data_path}. "
            "Download MachineLearningCSV.zip from unb.ca/cic/datasets/ids-2017.html "
            "and extract the CSV files into this folder."
        )

    print(f"Found {len(csv_files)} CSV files in {data_path}, loading...")
    frames = []
    for f in csv_files:
        df = pd.read_csv(f, encoding="latin1", low_memory=False)
        df.columns = df.columns.str.strip()  # remove leading/trailing spaces
        frames.append(df)
        print(f"  {f.name}: {len(df)} rows")

    full_df = pd.concat(frames, ignore_index=True)
    print(f"Total: {len(full_df)} rows")
    return full_df


def build_reduced_features(df: pd.DataFrame) -> pd.DataFrame:
    """Selects and renames columns according to FEATURE_MAPPING, computing
    packet_count as the sum of forward and backward packets."""
    missing = [
        col for feat, col in FEATURE_MAPPING.items()
        if col is not None and col not in df.columns
    ]
    if missing:
        raise KeyError(f"Expected columns not found in CSV: {missing}")

    reduced = pd.DataFrame()

    # flow_duration: expressed in microseconds in the original CSV, but
    # ESP32 publishes it in seconds -> conversion for consistency
    reduced["flow_duration"] = df["Flow Duration"] / 1_000_000.0

    reduced["packet_count"] = df["Total Fwd Packets"] + df["Total Backward Packets"]
    reduced["bytes_per_sec"] = df["Flow Bytes/s"]
    reduced["packets_per_sec"] = df["Flow Packets/s"]
    reduced["pkt_len_mean"] = df["Packet Length Mean"]
    reduced["pkt_len_std"] = df["Packet Length Std"]
    reduced["iat_mean"] = df["Flow IAT Mean"]
    reduced["iat_std"] = df["Flow IAT Std"]

    reduced["Label"] = df[LABEL_COLUMN].str.strip()

    return reduced


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Removes NaN, infinite values, and duplicates, which are common in CICIDS2017 CSVs."""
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


def validate_args(args: argparse.Namespace):
    """Validate training arguments to fail early with clear messages."""
    if not 0.0 < args.test_size < 1.0:
        raise ValueError("--test-size must be between 0 and 1 (exclusive).")
    if args.min_samples_per_class < 1:
        raise ValueError("--min-samples-per-class must be at least 1.")
    if args.n_estimators < 1:
        raise ValueError("--n-estimators must be at least 1.")


def plot_confusion_matrix(y_true, y_pred, labels, output_path: str):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.9), max(6, len(labels) * 0.8)))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)

    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Training IDS model on CICIDS2017 (reduced features)")
    parser.add_argument("--dataset", required=True, help="Folder containing CICIDS2017 CSV files")
    parser.add_argument("--output", default=str(ML_DIR / "model.joblib"), help="Output path for the model")
    parser.add_argument("--scaler-output", default=None,
                         help="Output path for the scaler (default: next to the model)")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of data for the test set")
    parser.add_argument("--n-estimators", type=int, default=200, help="Number of trees in the Random Forest")
    parser.add_argument("--max-depth", type=int, default=None, help="Maximum tree depth")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-samples-per-class", type=int, default=50,
                         help="Classes with fewer samples than this value are excluded")
    args = parser.parse_args()

    validate_args(args)

    resolved_dataset = resolve_path(args.dataset, ML_DIR)
    resolved_output = resolve_path(args.output, ML_DIR / "model.joblib")
    resolved_scaler_output = (
        resolve_path(args.scaler_output, Path(args.output).parent / "scaler.joblib")
        if args.scaler_output is not None
        else Path(resolved_output).parent / "scaler.joblib"
    )

    # -- Data loading and preparation -------------------------------------
    raw_df = load_dataset(resolved_dataset)
    reduced_df = build_reduced_features(raw_df)
    reduced_df = clean_dataset(reduced_df)

    print_class_distribution(reduced_df["Label"], "Class distribution (before filtering)")

    # Discard classes that are too rare: with too few samples, stratification
    # and per-class evaluation are not reliable.
    class_counts = reduced_df["Label"].value_counts()
    valid_classes = class_counts[class_counts >= args.min_samples_per_class].index
    excluded = set(class_counts.index) - set(valid_classes)
    if excluded:
        print(f"\nClasses excluded due to insufficient samples (< {args.min_samples_per_class}): {excluded}")
    reduced_df = reduced_df[reduced_df["Label"].isin(valid_classes)]

    X = reduced_df[FEATURE_ORDER]
    y = reduced_df["Label"]

    # -- Split train/test -------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )
    print_class_distribution(y_train, "Class distribution (train set)")

    # -- Normalization ----------------------------------------------------
    # Not strictly necessary for a Random Forest, but useful if in the future
    # you want to compare with scale-sensitive models (e.g., MLP).
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # -- Training ------------------------------------------------------
    print("\nTraining Random Forest...")
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        class_weight="balanced",
        n_jobs=-1,
        random_state=args.random_state,
    )
    model.fit(X_train_scaled, y_train)

    # -- Valutation -----------------------------------------------------
    y_pred = model.predict(X_test_scaled)

    print("\n=== Classification report ===")
    print(classification_report(y_test, y_pred, zero_division=0))

    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    labels_sorted = sorted(y.unique())
    cm_path = Path(str(resolved_output)).with_name(Path(str(resolved_output)).stem + "_confusion_matrix.png")
    plot_confusion_matrix(y_test, y_pred, labels_sorted, str(cm_path))

    # -- Feature importance ------------------------------------------------
    print("\n=== Feature importance ===")
    importances = sorted(zip(FEATURE_ORDER, model.feature_importances_), key=lambda x: -x[1])
    for feat, imp in importances:
        print(f"  {feat}: {imp:.4f}")

    # -- Save outputs ------------------------------------------------------
    ensure_parent_dir(resolved_output)
    ensure_parent_dir(resolved_scaler_output)
    joblib.dump(model, resolved_output)
    joblib.dump(scaler, resolved_scaler_output)
    print(f"\nModel saved to {resolved_output}")
    print(f"Scaler saved to {resolved_scaler_output}")


if __name__ == "__main__":
    main()
