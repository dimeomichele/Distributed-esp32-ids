"""
IDS - Training del modello su CICIDS2017 (feature ridotte per ESP32)
=======================================================================

Carica i CSV di CICIDS2017 (MachineLearningCSV.zip), seleziona solo le
8 feature che l'ESP32 può realmente calcolare in modalità promiscua su
rete cifrata, addestra un RandomForestClassifier multiclasse e salva
modello + scaler pronti per il subscriber MQTT.

Uso:
    python train.py --dataset ml/data/ --output ml/model.joblib

Requisiti:
    pip install pandas scikit-learn joblib matplotlib numpy
"""

import argparse
import glob
import os

import joblib
import matplotlib
matplotlib.use("Agg")  # niente display, salva solo su file
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Mappatura: nome feature usata dal firmware ESP32 -> colonna originale nel
# CSV di CICIDS2017 (CICFlowMeter). I nomi originali hanno spesso uno spazio
# iniziale: viene gestito con lo strip dei nomi colonna più sotto.
# ---------------------------------------------------------------------------

FEATURE_MAPPING = {
    "flow_duration": "Flow Duration",       # in microsecondi nel CSV originale
    "packet_count": None,                    # calcolata: Fwd + Bwd packets
    "bytes_per_sec": "Flow Bytes/s",
    "packets_per_sec": "Flow Packets/s",
    "pkt_len_mean": "Packet Length Mean",
    "pkt_len_std": "Packet Length Std",
    "iat_mean": "Flow IAT Mean",
    "iat_std": "Flow IAT Std",
}

LABEL_COLUMN = "Label"

# Deve corrispondere ESATTAMENTE all'ordine usato in ids_mqtt_subscriber.py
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
    """Carica e concatena tutti i CSV di CICIDS2017 presenti nella cartella."""
    csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(
            f"Nessun file CSV trovato in {data_dir}. "
            "Scarica MachineLearningCSV.zip da unb.ca/cic/datasets/ids-2017.html "
            "ed estrai i CSV in questa cartella."
        )

    print(f"Trovati {len(csv_files)} file CSV, caricamento in corso...")
    frames = []
    for f in csv_files:
        df = pd.read_csv(f, encoding="latin1", low_memory=False)
        df.columns = df.columns.str.strip()  # rimuove spazi iniziali/finali
        frames.append(df)
        print(f"  {os.path.basename(f)}: {len(df)} righe")

    full_df = pd.concat(frames, ignore_index=True)
    print(f"Totale: {len(full_df)} righe")
    return full_df


def build_reduced_features(df: pd.DataFrame) -> pd.DataFrame:
    """Seleziona e rinomina le colonne secondo FEATURE_MAPPING, calcolando
    packet_count come somma di pacchetti forward e backward."""
    missing = [
        col for feat, col in FEATURE_MAPPING.items()
        if col is not None and col not in df.columns
    ]
    if missing:
        raise KeyError(f"Colonne attese non trovate nel CSV: {missing}")

    reduced = pd.DataFrame()

    # flow_duration: CICFlowMeter la esprime in microsecondi, il firmware
    # ESP32 pubblica la durata in secondi -> conversione per coerenza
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
    """Rimuove NaN, infiniti e duplicati, comuni nei CSV di CICIDS2017."""
    before = len(df)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    df = df.drop_duplicates()

    after = len(df)
    print(f"Pulizia dati: {before} -> {after} righe ({before - after} rimosse)")
    return df


def print_class_distribution(y: pd.Series, title: str):
    print(f"\n{title}")
    counts = y.value_counts()
    for label, count in counts.items():
        print(f"  {label}: {count} ({count / len(y):.2%})")


def plot_confusion_matrix(y_true, y_pred, labels, output_path: str):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.9), max(6, len(labels) * 0.8)))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predetto")
    ax.set_ylabel("Reale")
    ax.set_title("Confusion Matrix")

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)

    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix salvata in {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Training modello IDS su CICIDS2017 (feature ridotte)")
    parser.add_argument("--dataset", required=True, help="Cartella con i CSV di CICIDS2017")
    parser.add_argument("--output", default="model.joblib", help="Percorso di output del modello")
    parser.add_argument("--scaler-output", default=None,
                         help="Percorso di output dello scaler (default: accanto al modello)")
    parser.add_argument("--test-size", type=float, default=0.2, help="Frazione dati per il test set")
    parser.add_argument("--n-estimators", type=int, default=200, help="Numero di alberi nella Random Forest")
    parser.add_argument("--max-depth", type=int, default=None, help="Profondità massima degli alberi")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-samples-per-class", type=int, default=50,
                         help="Classi con meno campioni di questo valore vengono escluse")
    args = parser.parse_args()

    scaler_output = args.scaler_output or os.path.join(
        os.path.dirname(args.output) or ".", "scaler.joblib"
    )

    # -- Caricamento e preparazione dati --------------------------------
    raw_df = load_dataset(args.dataset)
    reduced_df = build_reduced_features(raw_df)
    reduced_df = clean_dataset(reduced_df)

    print_class_distribution(reduced_df["Label"], "Distribuzione classi (prima del filtro)")

    # Scarta classi troppo rare: con pochissimi campioni la stratificazione
    # e la valutazione per classe non sono affidabili
    class_counts = reduced_df["Label"].value_counts()
    valid_classes = class_counts[class_counts >= args.min_samples_per_class].index
    excluded = set(class_counts.index) - set(valid_classes)
    if excluded:
        print(f"\nClassi escluse per scarsità di campioni (< {args.min_samples_per_class}): {excluded}")
    reduced_df = reduced_df[reduced_df["Label"].isin(valid_classes)]

    X = reduced_df[FEATURE_ORDER]
    y = reduced_df["Label"]

    # -- Split train/test -------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )
    print_class_distribution(y_train, "Distribuzione classi (train set)")

    # -- Normalizzazione ---------------------------------------------------
    # Non strettamente necessaria per una Random Forest, ma utile se in
    # futuro si vuole confrontare con modelli sensibili alla scala (es. MLP)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # -- Training ------------------------------------------------------
    print("\nTraining Random Forest in corso...")
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        class_weight="balanced",
        n_jobs=-1,
        random_state=args.random_state,
    )
    model.fit(X_train_scaled, y_train)

    # -- Valutazione -----------------------------------------------------
    y_pred = model.predict(X_test_scaled)

    print("\n=== Classification report ===")
    print(classification_report(y_test, y_pred, zero_division=0))

    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    labels_sorted = sorted(y.unique())
    cm_path = os.path.splitext(args.output)[0] + "_confusion_matrix.png"
    plot_confusion_matrix(y_test, y_pred, labels_sorted, cm_path)

    # -- Feature importance ------------------------------------------------
    print("\n=== Feature importance ===")
    importances = sorted(zip(FEATURE_ORDER, model.feature_importances_), key=lambda x: -x[1])
    for feat, imp in importances:
        print(f"  {feat}: {imp:.4f}")

    # -- Salvataggio -------------------------------------------------------
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    joblib.dump(model, args.output)
    joblib.dump(scaler, scaler_output)
    print(f"\nModello salvato in {args.output}")
    print(f"Scaler salvato in {scaler_output}")


if __name__ == "__main__":
    main()
