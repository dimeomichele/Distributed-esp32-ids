# ESP32 Intrusion Detection System

This project implements a split neural-network intrusion detection pipeline for an ESP32-S3 device and a Python MQTT subscriber. The ESP32 runs the first half of the model, sends the hidden activation over MQTT, and the server completes inference with the second half.

## Project structure

- `ml/` — training scripts, model artifacts, and TFLite split exports
- `firmware/esp32_ids_split_inference/` — Arduino sketch and ESP32 credentials template
- `subscriber/` — MQTT subscriber for server-side inference
- `tests/` — automated checks
- `docs/` — architecture diagrams and related assets

## Requirements

- Python 3.10+
- TensorFlow 2.x
- scikit-learn
- NumPy
- pandas
- matplotlib
- joblib
- paho-mqtt
- Arduino IDE or PlatformIO for ESP32 development
- Mosquitto broker (for local testing)

Install Python dependencies:

```bash
python -m venv .venv
# Windows:
# .venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -r subscriber/requirements.txt
```

## 1) Train the model

Place the CICIDS2017 CSV files in `ml/data/` and run:

```bash
python ml/train.py --dataset ml/data --output ml/model.keras
```

This should generate at least:

- `ml/model.keras`
- `ml/scaler.joblib`
- `ml/label_encoder.joblib`

## 2) Export split models

Run the split export script:

```bash
python ml/split/export_split_models.py \
  --model ml/model.keras \
  --scaler ml/scaler.joblib \
  --output-dir ml/split
```

This produces:

- `ml/split/split_edge.tflite`
- `ml/split/split_server.tflite`
- `ml/split/split_metadata.json`

## 3) Run the MQTT server subscriber

Start the broker and then run:

```bash
python subscriber/ids_subscriber.py \
  --broker localhost \
  --model ml/split/split_server.tflite \
  --encoder ml/label_encoder.joblib
```

## 4) Prepare the ESP32 model header

Generate the C header for the edge model:

```bash
python ml/split/make_model_header.py \
  --input ml/split/split_edge.tflite \
  --output firmware/esp32_ids_split_inference/model_data.h
```

## 5) Configure ESP32 secrets

Copy the example credentials file and fill in your real Wi‑Fi and MQTT details:

Windows:
```bat
copy firmware\esp32_ids_split_inference\secrets.h.example firmware\esp32_ids_split_inference\secrets.h
```

Linux/macOS:
```bash
cp firmware/esp32_ids_split_inference/secrets.h.example firmware/esp32_ids_split_inference/secrets.h
```

Then edit `firmware/esp32_ids_split_inference/secrets.h` and set:

- `WIFI_SSID`
- `WIFI_PASSWORD`
- `MQTT_BROKER`
- `MQTT_PORT`
- optional MQTT user/password if your broker requires authentication

## 6) MQTT payload format

The ESP32 sends the hidden activation produced by the edge portion of the model, not the raw eight features:

```json
{
  "inference_layer": 1,
  "device_id": "esp32-s3-01",
  "mac_a": "AA:BB:CC:DD:EE:FF",
  "mac_b": "11:22:33:44:55:66",
  "window_ms": 5000,
  "activation_size": 32,
  "activation": [0.12, -0.34, 0.91, ...]
}
```

The Python subscriber consumes this payload and runs only the server-side TFLite model.

## Notes

- Never commit local credentials, MQTT password files, or generated model/data artifacts.
- Use a public repository only with sanitized examples and demo data.
- Validate numerical equivalence between the original model and the split pipeline before considering the deployment stable.

## Repository readiness checklist

Before pushing:

- remove local secrets (`**/secrets.h`, `mosquitto.passwd`)
- ignore generated ML artifacts (`*.keras`, `*.joblib`, `*.tflite`, `*.png`)
- ignore logs and local virtual environments
- verify that no large datasets or credentials are staged
