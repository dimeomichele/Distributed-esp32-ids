"""
IDS - MQTT subscriber + ML inference (TensorFlow/Keras)
"""

import argparse
import json
import logging
import os
import queue
import threading
import time
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import paho.mqtt.client as mqtt
import tensorflow as tf


FEATURE_ORDER = [
    "flow_duration", "packet_count", "bytes_per_sec", "packets_per_sec",
    "pkt_len_mean", "pkt_len_std", "iat_mean", "iat_std",
]

MAX_QUEUE_SIZE = 256
DEFAULT_CONFIDENCE_THRESHOLD = 0.90


def build_feature_vector(payload: Dict[str, Any], scaler: Optional[Any] = None) -> np.ndarray:
    try:
        values = [float(payload[feature]) for feature in FEATURE_ORDER]
    except KeyError as exc:
        raise KeyError(f"Missing feature: {exc}") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError("One or more features are not numeric.") from exc

    values_array = np.asarray(values, dtype=np.float32)
    if not np.all(np.isfinite(values_array)):
        raise ValueError("Feature vector contains NaN or infinite values.")

    vector = values_array.reshape(1, -1)
    if scaler is not None:
        vector = scaler.transform(vector)
        if not np.all(np.isfinite(vector)):
            raise ValueError("Scaled feature vector contains NaN or infinite values.")

    return np.asarray(vector, dtype=np.float32)


def payload_to_features(payload: Dict[str, Any], scaler: Optional[Any] = None) -> np.ndarray:
    return build_feature_vector(payload, scaler=scaler)


def classify(vector: np.ndarray, model: Optional[Any] = None, label_encoder: Optional[Any] = None) -> Tuple[str, float]:
    if model is None:
        raise ValueError("A TensorFlow model must be provided.")
    if label_encoder is None:
        raise ValueError("A label encoder must be provided.")

    result = model(vector, training=False)
    proba = np.asarray(result.numpy()[0], dtype=np.float32)

    if len(proba) != len(label_encoder.classes_):
        raise RuntimeError("Model output size does not match the label encoder.")

    class_idx = int(np.argmax(proba))
    score = float(proba[class_idx])
    label = label_encoder.inverse_transform([class_idx])[0]
    return str(label), score


def handle_message(payload: Dict[str, Any], source: Optional[str] = None, model: Optional[Any] = None, scaler: Optional[Any] = None, label_encoder: Optional[Any] = None) -> Tuple[str, float]:
    if not isinstance(payload, dict):
        raise ValueError("MQTT payload must be a JSON object.")
    if model is None or label_encoder is None:
        raise ValueError("Model and label encoder are required for inference.")

    vector = build_feature_vector(payload, scaler=scaler)
    return classify(vector, model=model, label_encoder=label_encoder)


class IDSSubscriber:
    def __init__(
        self, broker: str, port: int, topic: str, model_path: str, scaler_path: str,
        encoder_path: str, mqtt_user: Optional[str] = None, mqtt_pass: Optional[str] = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.broker = broker
        self.port = port
        self.topic = topic
        self.confidence_threshold = confidence_threshold

        self._verify_files([model_path, scaler_path, encoder_path])
        logging.info("Loading ML models...")
        self.model = tf.keras.models.load_model(model_path)
        self.scaler = joblib.load(scaler_path)
        self.label_encoder = joblib.load(encoder_path)
        logging.info("ML models loaded successfully.")

        self.queue: queue.Queue[Tuple[Dict[str, Any], str]] = queue.Queue(maxsize=MAX_QUEUE_SIZE)
        self._stop_event = threading.Event()
        self._dropped_count = 0
        self._last_drop_log = 0.0

        self.client = mqtt.Client(client_id="ids-inference-subscriber", callback_api_version=mqtt.CallbackAPIVersion.VERSION2)
        self.client.reconnect_delay_set(min_delay=2, max_delay=30)

        if mqtt_user and mqtt_pass:
            self.client.username_pw_set(mqtt_user, mqtt_pass)

        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.on_disconnect = self._on_disconnect

    @staticmethod
    def _verify_files(filepaths: list[str]) -> None:
        for path in filepaths:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Missing file: {path}")

    def _on_connect(self, client: mqtt.Client, userdata: Any, flags: Any, reason_code: Any, properties: Any = None) -> None:
        if reason_code == 0:
            logging.info(f"Connected to MQTT broker {self.broker}:{self.port}")
            result = self.client.subscribe(self.topic)
            if result[0] != mqtt.MQTT_ERR_SUCCESS:
                logging.error(f"Failed to subscribe to topic '{self.topic}': {result[0]}")
                return
            logging.info(f"Listening on topic '{self.topic}'")
        else:
            logging.error(f"MQTT connection failed. Code: {reason_code}")

    def _on_message(self, client: mqtt.Client, userdata: Any, msg: mqtt.MQTTMessage) -> None:
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            logging.error(f"Invalid MQTT payload on topic '{msg.topic}': {exc}")
            return

        if not isinstance(payload, dict):
            logging.error("The MQTT payload is not a JSON object.")
            return

        try:
            self.queue.put_nowait((payload, msg.topic))
        except queue.Full:
            self._dropped_count += 1
            now = time.time()
            if now - self._last_drop_log > 1.0:
                logging.error(f"Inference queue full. Dropped {self._dropped_count} messages in the last interval.")
                self._dropped_count = 0
                self._last_drop_log = now

    def _on_disconnect(self, client: mqtt.Client, userdata: Any, disconnect_flags: Any, reason_code: Any, properties: Any) -> None:
        logging.warning(f"Disconnected from MQTT broker (reason_code={reason_code}).")

    def _build_feature_vector(self, payload: Dict[str, Any]) -> np.ndarray:
        return build_feature_vector(payload, scaler=self.scaler)

    def _classify(self, vector: np.ndarray) -> Tuple[str, float]:
        return classify(vector, model=self.model, label_encoder=self.label_encoder)

    def _inference_worker(self) -> None:
        logging.info("Inference worker started.")
        while not self._stop_event.is_set():
            try:
                payload, topic = self.queue.get(timeout=1.0)
            except queue.Empty:
                continue

            try:
                vector = self._build_feature_vector(payload)
                label, score = self._classify(vector)

                device = payload.get("device_id", "unknown")
                mac_a = payload.get("mac_a", "unknown")
                mac_b = payload.get("mac_b", "unknown")
                score_string = f"{score:.2%}"

                if label.upper() == "BENIGN":
                    logging.info(f"[{device}] BENIGN | score={score_string} | flow={mac_a} <-> {mac_b}")
                elif score < self.confidence_threshold:
                    logging.debug(f"Prediction below alert threshold | score={score_string} < {self.confidence_threshold:.2f} | class='{label}' | device={device}")
                else:
                    logging.warning(f"ALERT | class='{label}' | device={device} | score={score_string} | flow={mac_a} <-> {mac_b}")

            except KeyError as exc:
                logging.error(f"Feature error: {exc}")
            except ValueError as exc:
                logging.error(f"Invalid feature data: {exc}")
            except Exception as exc:
                logging.exception(f"Unexpected inference error: {exc}")
            finally:
                self.queue.task_done()
        logging.info("Inference worker stopped.")

    def start(self) -> None:
        worker = threading.Thread(target=self._inference_worker, name="ids-inference-worker", daemon=True)
        worker.start()
        logging.info(f"Connecting to MQTT broker {self.broker}:{self.port}...")
        try:
            self.client.connect(self.broker, self.port, keepalive=60)
        except Exception:
            self._stop_event.set()
            raise
        logging.info("Starting the MQTT network loop.")
        try:
            self.client.loop_forever()
        finally:
            self._stop_event.set()

    def stop(self) -> None:
        if self._stop_event.is_set():
            return
        logging.info("Stopping the IDS subscriber...")
        self._stop_event.set()
        try:
            self.client.disconnect()
        except Exception as exc:
            logging.warning(f"Error during MQTT disconnection: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="IDS TensorFlow/Keras MQTT subscriber")
    parser.add_argument("--broker", default=os.getenv("MQTT_BROKER", "localhost"), help="MQTT broker address")
    parser.add_argument("--port", type=int, default=int(os.getenv("MQTT_PORT", "1883")), help="MQTT broker port")
    parser.add_argument("--topic", default=os.getenv("MQTT_TOPIC", "ids/esp32/features"), help="MQTT topic")
    parser.add_argument("--model", default=os.getenv("MODEL_PATH", "ml/model.keras"), help="Keras model path")
    parser.add_argument("--scaler", default=os.getenv("SCALER_PATH", "ml/scaler.joblib"), help="Scaler path")
    parser.add_argument("--encoder", default=os.getenv("LABEL_ENCODER_PATH", "ml/label_encoder.joblib"), help="Label encoder path")
    parser.add_argument("--user", default=os.getenv("MQTT_USER"), help="MQTT username")
    parser.add_argument("--password", default=os.getenv("MQTT_PASS"), help="MQTT password")
    parser.add_argument("--threshold", type=float, default=float(os.getenv("IDS_THRESHOLD", DEFAULT_CONFIDENCE_THRESHOLD)), help="Minimum score required to generate an alert")
    parser.add_argument("--log", default=os.getenv("LOG_FILE", "ids_alerts.log"), help="Log file path")
    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0.0 and 1.0")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(args.log, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    try:
        ids = IDSSubscriber(
            broker=args.broker, port=args.port, topic=args.topic, model_path=args.model,
            scaler_path=args.scaler, encoder_path=args.encoder, mqtt_user=args.user,
            mqtt_pass=args.password, confidence_threshold=args.threshold,
        )
    except Exception as exc:
        logging.exception(f"Unable to initialize the IDS subscriber: {exc}")
        raise

    try:
        ids.start()
    except KeyboardInterrupt:
        logging.info("Keyboard interrupt received (Ctrl+C).")
    finally:
        ids.stop()


if __name__ == "__main__":
    main()