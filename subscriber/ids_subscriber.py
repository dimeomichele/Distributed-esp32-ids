"""
IDS - MQTT server-side inference for the second half of a split TFLite model.

Usage:
    python ids_split_subscriber.py \
        --broker localhost \
        --model ml/split/split_server.tflite \
        --encoder ml/label_encoder.joblib
"""

import argparse
import json
import logging
import os
import queue
import threading
from typing import Any, Dict

import numpy as np
import paho.mqtt.client as mqtt
import tensorflow as tf
import joblib


DEFAULT_TOPIC = "ids/esp32/features"
MAX_QUEUE_SIZE = 256


class TFLiteServerModel:
    def __init__(self, model_path: str):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Server TFLite model not found: {model_path}")

        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        inputs = self.interpreter.get_input_details()
        outputs = self.interpreter.get_output_details()

        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Server model must have exactly one input and one output.")

        self.input = inputs[0]
        self.output = outputs[0]

        if self.input["dtype"] != np.float32:
            raise ValueError(
                f"Expected float32 server input, got {self.input['dtype']}."
            )

        if self.output["dtype"] != np.float32:
            raise ValueError(
                f"Expected float32 server output, got {self.output['dtype']}."
            )

        logging.info(
            "TFLite server model loaded: input=%s output=%s",
            self.input["shape"],
            self.output["shape"],
        )

    # Run inference on the server model using the provided activation vector.
    def predict(self, activation):
        x = np.asarray(activation, dtype=np.float32)

        expected = int(np.prod(self.input["shape"]))
        if x.size != expected:
            raise ValueError(
                f"Expected {expected} activation values, received {x.size}."
            )

        if not np.isfinite(x).all():
            raise ValueError("Activation vector contains NaN or infinite values.")

        x = x.reshape(self.input["shape"])

        self.interpreter.set_tensor(self.input["index"], x)
        self.interpreter.invoke()

        result = self.interpreter.get_tensor(self.output["index"])[0]
        result = np.asarray(result, dtype=np.float32)

        if not np.isfinite(result).all():
            raise ValueError("TFLite output contains NaN or infinite values.")

        class_index = int(np.argmax(result))
        confidence = float(result[class_index])

        return class_index, confidence, result


class IDSSubscriber:
    def __init__(
        self,
        broker,
        port,
        topic,
        model_path,
        encoder_path,
        mqtt_user=None,
        mqtt_pass=None,
    ):
        self.broker = broker
        self.port = port
        self.topic = topic
        self.model = TFLiteServerModel(model_path)

        if not os.path.isfile(encoder_path):
            raise FileNotFoundError(f"Label encoder not found: {encoder_path}")

        self.encoder = joblib.load(encoder_path)

        self.queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
        self.stop_event = threading.Event()
        self.worker = None

        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id="ids-split-server",
        )

        if mqtt_user:
            self.client.username_pw_set(mqtt_user, mqtt_pass)

        self.client.reconnect_delay_set(min_delay=2, max_delay=30)
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        self.client.on_disconnect = self.on_disconnect

    # MQTT callback for when the client connects to the broker.
    def on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            result, _ = client.subscribe(self.topic, qos=0)
            if result == mqtt.MQTT_ERR_SUCCESS:
                logging.info("Subscribed to %s", self.topic)
            else:
                logging.error("MQTT subscribe failed: %s", result)
        else:
            logging.error("MQTT connection failed: %s", reason_code)
            
    # MQTT callback for when the client disconnects from the broker.
    def on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties):
        if not self.stop_event.is_set():
            logging.warning("Disconnected from MQTT broker: %s", reason_code)

    # MQTT callback for when a message is received on the subscribed topic.
    def on_message(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            logging.error("Invalid MQTT JSON: %s", exc)
            return

        if not isinstance(payload, dict):
            logging.error("MQTT payload is not a JSON object.")
            return

        try:
            self.queue.put_nowait(payload)
        except queue.Full:
            logging.error("Server inference queue is full; message dropped.")

    # Worker thread loop that processes incoming MQTT messages and performs inference.
    def worker_loop(self):
        logging.info("Server inference worker started.")

        while not self.stop_event.is_set():
            try:
                payload = self.queue.get(timeout=1.0)
            except queue.Empty:
                continue

            try:
                if payload.get("inference_layer") != 1:
                    raise ValueError("Unexpected inference_layer in MQTT payload.")

                activation = payload.get("activation")
                if not isinstance(activation, list):
                    raise ValueError("Missing activation array.")

                class_index, confidence, probabilities = self.model.predict(activation)

                try:
                    label = str(self.encoder.inverse_transform([class_index])[0])
                except Exception:
                    label = f"class_{class_index}"

                device = payload.get("device_id", "unknown")
                mac_a = payload.get("mac_a", "unknown")
                mac_b = payload.get("mac_b", "unknown")

                if label.upper() == "BENIGN":
                    logging.info(
                        "[%s] BENIGN | score=%.2f%% | flow=%s <-> %s",
                        device,
                        confidence * 100.0,
                        mac_a,
                        mac_b,
                    )
                else:
                    logging.warning(
                        "ALERT | class='%s' | score=%.2f%% | device=%s | flow=%s <-> %s | class_index=%d | confidence=%.4f | probabilities=%s",
                        label,
                        confidence * 100.0,
                        device,
                        mac_a,
                        mac_b,
                        class_index,
                        confidence,
                        probabilities
                    )

            except Exception as exc:
                logging.exception("Server inference error: %s", exc)
            finally:
                self.queue.task_done()

        logging.info("Server inference worker stopped.")

    def start(self):
        self.worker = threading.Thread(
            target=self.worker_loop,
            name="ids-split-server-worker",
            daemon=True,
        )
        self.worker.start()

        logging.info("Connecting to MQTT broker %s:%s", self.broker, self.port)
        self.client.connect(self.broker, self.port, keepalive=60)

        try:
            self.client.loop_forever(retry_first_connection=True)
        finally:
            self.stop_event.set()

    def stop(self):
        if self.stop_event.is_set():
            return

        self.stop_event.set()

        if self.client.is_connected():
            try:
                self.client.disconnect()
            except Exception:
                logging.exception("MQTT disconnect failed.")

        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=3.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--broker", default=os.getenv("MQTT_BROKER", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MQTT_PORT", "1883")))
    parser.add_argument("--topic", default=os.getenv("MQTT_TOPIC", DEFAULT_TOPIC))
    parser.add_argument("--model", default="ml/split/split_server.tflite")
    parser.add_argument("--encoder", default="ml/label_encoder.joblib")
    parser.add_argument("--user", default=os.getenv("MQTT_USER"))
    parser.add_argument("--password", default=os.getenv("MQTT_PASS"))
    parser.add_argument("--log", default="ids_alerts.log")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(args.log, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    subscriber = IDSSubscriber(
        broker=args.broker,
        port=args.port,
        topic=args.topic,
        model_path=args.model,
        encoder_path=args.encoder,
        mqtt_user=args.user,
        mqtt_pass=args.password,
    )

    try:
        subscriber.start()
    except KeyboardInterrupt:
        logging.info("Keyboard interrupt.")
    finally:
        subscriber.stop()


if __name__ == "__main__":
    main()
