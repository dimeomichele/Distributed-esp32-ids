"""
IDS - MQTT subscriber + ML inference
=====================================

Receives the flow features computed by the ESP32 from the MQTT broker
(published as JSON on a dedicated topic), runs inference with an ML model
already trained offline on CICIDS2017, and logs/alerts based on the
classification result.

Requirements:
    pip install paho-mqtt scikit-learn joblib pandas

Before using this script:
    1. Train the model on CICIDS2017 (e.g., RandomForestClassifier)
    2. Save it with joblib: joblib.dump(model, "model.joblib")
    3. Save the scaler as well (if used) and the feature list in the correct order
"""

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import paho.mqtt.client as mqtt

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MQTT_BROKER = "localhost"
MQTT_PORT = 1883
MQTT_TOPIC = "ids/esp32/features"
MQTT_CLIENT_ID = "ids-inference-subscriber"

MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"  # None if no scaler was used during training

# EXACT feature order required by the model.
# It must match the ones used during training (after reduced feature
# selection) and the ones the ESP32 sends in the JSON payload.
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

LOG_FILE = PROJECT_ROOT / "ids_alerts.log"


def resolve_artifact_path(path_value: str | Path | None, default_name: str) -> Path:
    """Resolve model and scaler paths relative to the project root."""
    if path_value is None:
        return PROJECT_ROOT / default_name
    candidate = Path(path_value)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate


def configure_logger(log_path: str | Path = LOG_FILE) -> logging.Logger:
    """Create a logger without duplicating handlers on repeated imports or runs."""
    logger = logging.getLogger("ids")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


logger = configure_logger(LOG_FILE)
model = None
scaler = None


def load_model_and_scaler(model_path: str | Path | None = None, scaler_path: str | Path | None = None):
    """Load the ML model and optional scaler from files resolved relative to the project root."""
    resolved_model_path = resolve_artifact_path(model_path, MODEL_PATH)
    if not resolved_model_path.exists():
        raise FileNotFoundError(f"Model file not found: {resolved_model_path}")

    logger.info("Loading model from %s", resolved_model_path)
    model = joblib.load(resolved_model_path)

    resolved_scaler_path = resolve_artifact_path(scaler_path, SCALER_PATH)
    scaler = None
    if resolved_scaler_path.exists():
        scaler = joblib.load(resolved_scaler_path)
        logger.info("Scaler loaded from %s", resolved_scaler_path)
    else:
        logger.info("No scaler found; assuming input is already normalized or not required")

    return model, scaler


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def build_feature_vector(payload: dict, scaler=None, feature_order: list[str] | None = None) -> np.ndarray:
    """Build a numpy feature vector ordered to match the trained model."""
    ordered_features = feature_order or FEATURE_ORDER

    missing = [feat for feat in ordered_features if feat not in payload]
    if missing:
        raise KeyError(f"Missing required feature(s) in payload: {missing}")

    values = [float(payload[feat]) for feat in ordered_features]
    vector = np.array(values, dtype=np.float64).reshape(1, -1)
    if scaler is not None:
        vector = scaler.transform(vector)
    return vector


def payload_to_features(payload: dict, scaler=None) -> np.ndarray:
    """Backward-compatible alias for feature conversion."""
    return build_feature_vector(payload, scaler=scaler)


def classify(vector: np.ndarray, model=None):
    """Runs inference and returns (label, confidence)."""
    model = model or globals().get("model")
    if model is None:
        raise RuntimeError("No model is loaded; call load_model_and_scaler() before inference.")

    prediction = model.predict(vector)[0]
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vector)[0]
        confidence = float(np.max(proba))
    return prediction, confidence


def handle_message(payload: dict, source: str | None = None, model=None, scaler=None):
    """Full pipeline: parsing -> inference -> log/alert."""
    vector = build_feature_vector(payload, scaler=scaler)
    label, confidence = classify(vector, model=model)

    device = source or payload.get("device_id", "unknown")
    conf_str = f"{confidence:.2%}" if confidence is not None else "n/d"

    if str(label).upper() == "BENIGN":
        logger.info("[%s] Normal traffic (conf. %s)", device, conf_str)
    else:
        logger.warning(
            "ALERT: possible attack '%s' detected by %s (conf. %s) | features: %s",
            label, device, conf_str, payload,
        )


# ---------------------------------------------------------------------------
# MQTT callback
# ---------------------------------------------------------------------------

def on_connect(client, userdata, flags, reason_code, properties=None):
    if reason_code == 0:
        logger.info("Connected to MQTT broker %s:%s", MQTT_BROKER, MQTT_PORT)
        client.subscribe(MQTT_TOPIC)
        logger.info("Subscribed to topic '%s'", MQTT_TOPIC)
    else:
        logger.error("MQTT connection failed, reason_code=%s", reason_code)


def on_message(client, userdata, msg):
    try:
        payload = json.loads(msg.payload.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        logger.error("Invalid payload on topic %s: %s", msg.topic, e)
        return

    try:
        handle_message(payload)
    except KeyError as e:
        logger.error("Error in received features: %s", e)
    except Exception as e:  # do not block the subscriber for a single error
        logger.exception("Unexpected error during classification: %s", e)


def on_disconnect(client, userdata, reason_code, properties=None):
    logger.warning("Disconnected from broker (reason_code=%s), reconnecting...", reason_code)


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

def main():
    global model, scaler

    model, scaler = load_model_and_scaler()

    client = mqtt.Client(
        client_id=MQTT_CLIENT_ID,
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
    )
    client.on_connect = on_connect
    client.on_message = on_message
    client.on_disconnect = on_disconnect

    client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
    logger.info("Starting MQTT loop (Ctrl+C to exit)")
    client.loop_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Shutdown requested by user")
