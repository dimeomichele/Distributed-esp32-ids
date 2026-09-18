"""
IDS - Subscriber MQTT + inferenza ML
=====================================

Riceve dal broker MQTT le feature di flusso calcolate dall'ESP32
(pubblicate in formato JSON su un topic dedicato), esegue l'inferenza
con un modello ML già addestrato offline su CICIDS2017 e genera
log/alert in base alla classificazione.

Requisiti:
    pip install paho-mqtt scikit-learn joblib pandas

Prima di usare questo script:
    1. Addestra il modello su CICIDS2017 (es. RandomForestClassifier)
    2. Salvalo con joblib: joblib.dump(model, "model.joblib")
    3. Salva anche lo scaler (se usato) e l'elenco delle feature nell'ordine corretto
"""

import json
import logging
from datetime import datetime

import joblib
import numpy as np
import paho.mqtt.client as mqtt

# ---------------------------------------------------------------------------
# Configurazione
# ---------------------------------------------------------------------------

MQTT_BROKER = "localhost"      # indirizzo del broker MQTT
MQTT_PORT = 1883
MQTT_TOPIC = "ids/esp32/features"
MQTT_CLIENT_ID = "ids-inference-subscriber"

MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"   # None se non usi normalizzazione

# Ordine ESATTO delle feature richieste dal modello.
# Deve corrispondere a quelle usate in fase di training (dopo la feature
# selection ridotta) e a quelle che l'ESP32 invia nel payload JSON.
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

LOG_FILE = "ids_alerts.log"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
)
logger = logging.getLogger("ids")

# ---------------------------------------------------------------------------
# Caricamento modello
# ---------------------------------------------------------------------------

logger.info("Caricamento modello da %s", MODEL_PATH)
model = joblib.load(MODEL_PATH)

scaler = None
try:
    scaler = joblib.load(SCALER_PATH)
    logger.info("Scaler caricato da %s", SCALER_PATH)
except FileNotFoundError:
    logger.info("Nessuno scaler trovato, si assume input già normalizzato o non necessario")


# ---------------------------------------------------------------------------
# Funzioni core
# ---------------------------------------------------------------------------

def payload_to_features(payload: dict) -> np.ndarray:
    """Converte il dizionario JSON ricevuto in un vettore numpy ordinato
    secondo FEATURE_ORDER. Solleva KeyError se manca una feature attesa."""
    try:
        values = [float(payload[feat]) for feat in FEATURE_ORDER]
    except KeyError as e:
        raise KeyError(f"Feature mancante nel payload: {e}")
    vector = np.array(values, dtype=np.float64).reshape(1, -1)
    if scaler is not None:
        vector = scaler.transform(vector)
    return vector


def classify(vector: np.ndarray):
    """Esegue l'inferenza e ritorna (etichetta, confidenza)."""
    prediction = model.predict(vector)[0]
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vector)[0]
        confidence = float(np.max(proba))
    return prediction, confidence


def handle_message(payload: dict, source: str | None = None):
    """Pipeline completa: parsing -> inferenza -> log/alert."""
    vector = payload_to_features(payload)
    label, confidence = classify(vector)

    device = source or payload.get("device_id", "unknown")
    conf_str = f"{confidence:.2%}" if confidence is not None else "n/d"

    if str(label).upper() == "BENIGN":
        logger.info("[%s] Traffico normale (conf. %s)", device, conf_str)
    else:
        logger.warning(
            "ALERT: possibile attacco '%s' rilevato da %s (conf. %s) | feature: %s",
            label, device, conf_str, payload,
        )


# ---------------------------------------------------------------------------
# Callback MQTT
# ---------------------------------------------------------------------------

def on_connect(client, userdata, flags, reason_code, properties=None):
    if reason_code == 0:
        logger.info("Connesso al broker MQTT %s:%s", MQTT_BROKER, MQTT_PORT)
        client.subscribe(MQTT_TOPIC)
        logger.info("Sottoscritto al topic '%s'", MQTT_TOPIC)
    else:
        logger.error("Connessione MQTT fallita, reason_code=%s", reason_code)


def on_message(client, userdata, msg):
    try:
        payload = json.loads(msg.payload.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        logger.error("Payload non valido su topic %s: %s", msg.topic, e)
        return

    try:
        handle_message(payload)
    except KeyError as e:
        logger.error("Errore nelle feature ricevute: %s", e)
    except Exception as e:  # non blocca il subscriber per un singolo errore
        logger.exception("Errore imprevisto durante la classificazione: %s", e)


def on_disconnect(client, userdata, reason_code, properties=None):
    logger.warning("Disconnesso dal broker (reason_code=%s), riprovo...", reason_code)


# ---------------------------------------------------------------------------
# Avvio
# ---------------------------------------------------------------------------

def main():
    client = mqtt.Client(
        client_id=MQTT_CLIENT_ID,
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
    )
    client.on_connect = on_connect
    client.on_message = on_message
    client.on_disconnect = on_disconnect

    client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
    logger.info("Avvio del loop MQTT (Ctrl+C per uscire)")
    client.loop_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Arresto richiesto dall'utente")
