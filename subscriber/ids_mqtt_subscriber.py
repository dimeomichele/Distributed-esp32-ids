"""
IDS - MQTT subscriber + ML inference (TensorFlow/Keras)

Receives flow features from the MQTT broker calculated by the ESP32
(published as JSON on a dedicated topic), runs inference with a Keras model
pretrained offline on CICIDS2017 (train.py), and generates logs/alerts based
on the classification.

Requirements:
    pip install paho-mqtt tensorflow joblib numpy

Before using this script, run train.py: it generates model.keras,
scaler.joblib, and label_encoder.joblib in the same folder.
"""

import json
import logging
import os

import joblib
import numpy as np
import paho.mqtt.client as mqtt
import tensorflow as tf


# Configuration

MQTT_BROKER = "localhost"      # MQTT broker address
MQTT_PORT = 1883
MQTT_TOPIC = "ids/esp32/features"
MQTT_CLIENT_ID = "ids-inference-subscriber"

MODEL_PATH = "ml/model.keras"
SCALER_PATH = "ml/scaler.joblib"
LABEL_ENCODER_PATH = "ml/label_encoder.joblib"

# Exact feature order required by the model.
# It must match the features used during training (after the reduced feature
# selection) and the ones sent by the ESP32 in the JSON payload.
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


# Logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
)
logger = logging.getLogger("ids")

model = None
scaler = None
label_encoder = None


# Load model artifacts

def load_model_artifacts(model_path: str = MODEL_PATH,
                        scaler_path: str = SCALER_PATH,
                        label_encoder_path: str = LABEL_ENCODER_PATH):
    """Loads the trained model, scaler, and label encoder if they exist."""
    global model, scaler, label_encoder

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
    if not os.path.exists(label_encoder_path):
        raise FileNotFoundError(f"Label encoder file not found: {label_encoder_path}")

    logger.info("Loading model from %s", model_path)
    model = tf.keras.models.load_model(model_path)

    logger.info("Loading scaler from %s", scaler_path)
    scaler = joblib.load(scaler_path)

    logger.info("Loading label encoder from %s", label_encoder_path)
    label_encoder = joblib.load(label_encoder_path)
    return model, scaler, label_encoder


try:
    load_model_artifacts()
except FileNotFoundError:
    logger.warning("Model artifacts not found yet; they will be loaded when the subscriber starts.")


# Core functions

def build_feature_vector(payload: dict, scaler=None) -> np.ndarray:
    """Converts the received JSON dictionary into a NumPy vector ordered by
    FEATURE_ORDER. Raises KeyError if an expected feature is missing."""
    try:
        values = [float(payload[feat]) for feat in FEATURE_ORDER]
    except KeyError as e:
        raise KeyError(f"Missing feature in payload: {e}")
    vector = np.array(values, dtype=np.float64).reshape(1, -1)
    if scaler is not None:
        vector = scaler.transform(vector)
    return vector


def payload_to_features(payload: dict) -> np.ndarray:
    """Backward-compatible wrapper around build_feature_vector."""
    return build_feature_vector(payload)


def classify(vector: np.ndarray):
    """Runs inference and returns (label, confidence).

    The Keras model returns a probability vector (softmax) for all classes;
    the class with the highest probability is selected and converted back to the
    original text label through the label encoder saved during training.
    """
    if model is None:
        raise RuntimeError("Model is not loaded. Run load_model_artifacts() first.")
    if label_encoder is None:
        raise RuntimeError("Label encoder is not loaded. Run load_model_artifacts() first.")

    proba = model.predict(vector, verbose=0)[0]
    class_idx = int(np.argmax(proba))
    label = label_encoder.inverse_transform([class_idx])[0]
    confidence = float(proba[class_idx])
    return label, confidence


def handle_message(payload: dict, source: str | None = None):
    """Complete pipeline: parse -> inference -> log/alert."""
    vector = build_feature_vector(payload, scaler=scaler)
    label, confidence = classify(vector)

    device = source or payload.get("device_id", "unknown")
    conf_str = f"{confidence:.2%}" if confidence is not None else "n/d"

    if str(label).upper() == "BENIGN":
        logger.info("[%s] Normal traffic (conf. %s)", device, conf_str)
    else:
        logger.warning(
            "ALERT: possible attack '%s' detected by %s (conf. %s) | features: %s",
            label, device, conf_str, payload,
        )



# MQTT callbacks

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
    except Exception as e:  # does not block the subscriber for one single error
        logger.exception("Unexpected error during classification: %s", e)


def on_disconnect(client, userdata, reason_code, properties=None):
    logger.warning("Disconnected from broker (reason_code=%s), retrying...", reason_code)



# Startup

def main():
    try:
        load_model_artifacts()
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        raise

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
        logger.info("Shutdown requested by the user")
