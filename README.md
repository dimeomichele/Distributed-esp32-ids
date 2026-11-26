# Distributed ESP32 IDS

Canonical repository: [dimeomichele/Distributed-esp32-ids](https://github.com/dimeomichele/Distributed-esp32-ids).

This project is a prototype intrusion detection pipeline for Wi-Fi traffic. An ESP32-S3 observes data frames in promiscuous mode, aggregates statistics for MAC-address pairs, and runs the edge portion of a neural network. It sends the resulting activations over MQTT to a Python server, which completes the classification.

## Architecture

The current training model uses eight flow features, two hidden Dense layers (96 and 64 units), and a Softmax output with one unit per class:

```text
8 features -> Dense(96, ReLU) -> Dense(64, ReLU) -> Dense(N, Softmax)
```

The StandardScaler is folded into the ESP32 model during export, so the device receives raw feature values. The ESP32 sends 64 float32 activations to the server.

The firmware uses nominal five-second windows and a table with capacity for 24 MAC pairs. When the table is full, packets for new pairs are dropped from aggregation. The eight features are flow duration, packet count, bytes/s, packets/s, mean and standard deviation of packet length, and mean and standard deviation of inter-arrival time.

The training data is CICIDS2017. Its features describe IP flows, whereas the firmware computes statistics from Wi-Fi frames grouped by MAC pair. Matching feature names does not establish that the measurements are semantically equivalent; test-set results should not be treated as validation on live traffic.

![Distributed ESP32 IDS architecture](docs/architecture_ids_esp32.svg)

## Repository layout

- `ml/train.py` — trains the model and saves its scaler, label encoder, evaluation report, and training history
- `ml/split/` — exports the edge and server TFLite models and checks split-model equivalence
- `subscriber/ids_subscriber.py` — MQTT subscriber for server-side inference
- `firmware/esp32_ids_split_inference/` — ESP32-S3 sketch and credentials template
- `tests/` — Python unit tests
- `docs/` — architecture diagram

## Requirements and installation

- Python 3.10 or newer
- Packages listed in `requirements.txt` and `subscriber/requirements.txt`
- Mosquitto for MQTT testing
- Arduino IDE or PlatformIO, ESP32-S3 board support, PubSubClient, ArduinoJson, and a compatible TensorFlow Lite Micro library for firmware

From the repository root, create a Python environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r subscriber/requirements.txt
```

On Linux/macOS, activate the environment with `source .venv/bin/activate` and run the same `pip install` commands.

## Train the model

Download CICIDS2017 separately and place its CSV files in `ml/data/`. The dataset is intentionally excluded from Git.

```powershell
python ml/train.py --dataset ml/data --output ml/model.keras
```

The command saves the model, scaler, and label encoder under `ml/`, along with the evaluation report, training history, and confusion-matrix plots.

With the command above, the evaluation artifacts are `ml/model_evaluation.json`, `ml/model_training_history.csv`, `ml/model_confusion_matrix_normalized.png`, `ml/model_confusion_matrix_counts.png`, and `ml/model_training_curves.png`. The JSON report records test metrics, per-class precision/recall/F1, class counts, split sizes, dataset files, and training configuration. Defaults include a 20% test split, 10% validation split, random seed 42, and exclusion of classes with fewer than 100 samples. The training output prints the classification report and Macro/Weighted F1 as well.

## Export and verify split models

Export both TFLite models from the trained model:

```powershell
python ml/split/export_split_models.py --model ml/model.keras --scaler ml/scaler.joblib --output-dir ml/split
```

Then verify that the split inference matches the original model:

```powershell
python ml/split/test_split_equivalence.py
```

Run the export again whenever the source model or scaler changes. The generated models and metadata are local build artifacts and are excluded from Git.

## Configure MQTT

The supplied `mosquitto.conf` binds to loopback and allows anonymous connections; it is for local development on the same computer as the subscriber only. Start the broker from the repository root:

```powershell
mosquitto -c mosquitto.conf
```

The current firmware connects to MQTT without username/password authentication. Do not expose an unauthenticated broker to a LAN or the internet. To test from an ESP32 over a LAN, configure a broker reachable on the LAN and restrict access to a trusted network; adding broker authentication also requires implementing it in the firmware. Never commit credentials or password files.

## Run server-side inference

With the broker and split models available, start the subscriber:

```powershell
python subscriber/ids_subscriber.py --broker localhost --model ml/split/split_server.tflite --encoder ml/label_encoder.joblib
```

The subscriber listens on `ids/esp32/features` by default. Override broker options with `--broker`, `--port`, `--topic`, `--user`, and `--password`, or use the `MQTT_BROKER`, `MQTT_PORT`, `MQTT_TOPIC`, `MQTT_USER`, and `MQTT_PASS` environment variables.

## Prepare and configure the ESP32

Generate the edge model header in the sketch directory:

```powershell
python ml/split/make_model_header.py --input ml/split/split_edge.tflite --output firmware/esp32_ids_split_inference/model_data.h
```

Copy `firmware/esp32_ids_split_inference/secrets.h.example` to `secrets.h` in the same directory and set the Wi-Fi and MQTT values. `secrets.h` and the generated `model_data.h` are ignored by Git. Open `esp32_ids_split_inference.ino` in the Arduino IDE or PlatformIO, install the required libraries, and build for the ESP32-S3.

The sketch publishes the intermediate activation vector and flow metadata as JSON. The `activation` array contains 64 values for the current model. At startup, the firmware prints heap statistics, PSRAM statistics, the edge-model size, and the configured tensor-arena size to the serial monitor at 115200 baud. These are startup readings, not a measured peak during operation. The current firmware does not measure inference duration or end-to-end MQTT latency.

## Tests

Run the Python unit tests from the repository root:

```powershell
python -m pytest -q
```

The split-equivalence check is a separate command because it requires locally generated model artifacts; run it after exporting the models.

## Before pushing

- Check `git status` and review the exact files being staged.
- Do not add Wi-Fi credentials, MQTT password files, CICIDS2017 data, generated model binaries, or runtime logs.
- The `.gitignore` excludes these local files, but it does not remove files that were already committed or explicitly staged.
