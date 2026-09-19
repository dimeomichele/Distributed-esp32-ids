# ESP32 IDS with ML Classification (CICIDS2017)

This project implements a lightweight distributed intrusion detection pipeline:

- an ESP32-S3 captures WiFi traffic in promiscuous mode,
- it aggregates 802.11 traffic into per-flow statistics,
- it publishes the extracted features over MQTT,
- a Python subscriber performs ML inference on the PC,
- the model is trained on a reduced CICIDS2017 feature set compatible with encrypted WiFi constraints.

The project is designed for research and lab testing, not for production deployment.

## Architecture

```text
WiFi traffic
      │  (802.11 frames)
      ▼
ESP32-S3 — promiscuous sniffing
      │
      ▼
ESP32-S3 — per-flow feature extraction (Welford, 5s window)
      │  (JSON over MQTT)
      ▼
MQTT broker (Mosquitto)
      │
      ▼
PC — ML model (scikit-learn)
      │
      ▼
PC — logs / alerts
```

## Important constraint

On encrypted WiFi networks (WPA2/WPA3), the ESP32 cannot read the original IP payload in clear text. Because of this, the project uses a reduced feature set derived from the 802.11 header and timing data only.

This keeps the training data and live inference consistent, but it means the model is trained on only 8 reduced features instead of the full CICIDS2017 feature set.

## Repository structure

```text
esp32-IntrusionDetectionSystem/
├── firmware/
│   ├── esp32_ids_sniffer.ino
│   └── secrets.h.example
├── ml/
│   ├── data/
│   ├── notebooks/
│   ├── train.py
│   └── __pycache__/
├── subscriber/
│   └── ids_mqtt_subscriber.py
├── tests/
│   └── test_subscriber.py
├── .gitignore
├── README.md
└── ids_alerts.log   # generated at runtime
```

## Features used

The subscriber and training script expect the following 8 features in this exact order:

| Feature | Description |
|---|---|
| `flow_duration` | flow duration in seconds |
| `packet_count` | total packets observed in the window |
| `bytes_per_sec` | total bytes divided by duration |
| `packets_per_sec` | total packets divided by duration |
| `pkt_len_mean` | mean packet length |
| `pkt_len_std` | standard deviation of packet length |
| `iat_mean` | mean inter-arrival time |
| `iat_std` | standard deviation of inter-arrival time |

## Setup

### 1. ESP32 firmware

Requirements:

- Arduino IDE
- ESP32-S3 board support
- `PubSubClient`
- `ArduinoJson`

Steps:

1. Copy `firmware/secrets.h.example` to `firmware/secrets.h`.
2. Fill in your WiFi SSID, password, MQTT broker address, and port.
3. Open `firmware/esp32_ids_sniffer.ino` in the Arduino IDE.
4. Select the correct ESP32-S3 board and upload the sketch.
5. Open the Serial Monitor at 115200 baud to verify the connection and MQTT publishing.

### 2. MQTT broker

Install and run Mosquitto:

```bash
# Ubuntu / Debian
sudo apt update
sudo apt install mosquitto mosquitto-clients

# start broker
mosquitto -v
```

Quick local test:

```bash
mosquitto_sub -h localhost -t ids/esp32/features
mosquitto_pub -h localhost -t ids/esp32/features -m '{"test":1}'
```

### 3. Train the model on the PC

Install dependencies:

```bash
pip install -r requirements.txt
```

If a `requirements.txt` file is not present in the root, install the required Python packages manually:

```bash
pip install pandas numpy scikit-learn joblib matplotlib paho-mqtt
```

Then train the model:

```bash
python ml/train.py --dataset ml/data --output ml/model.joblib
```

The CICIDS2017 dataset must be downloaded from:
[unb.ca/cic/datasets/ids-2017.html](https://www.unb.ca/cic/datasets/ids-2017.html)

and placed in `ml/data/`.

### 4. Run the subscriber and inference loop

From the project root:

```bash
python subscriber/ids_mqtt_subscriber.py
```

The subscriber:

- subscribes to the MQTT topic `ids/esp32/features`
- converts incoming JSON payloads to the 8-feature vector
- loads the trained model and optional scaler
- logs benign traffic and raises alerts for suspicious traffic
- writes logs to the console and to the generated `ids_alerts.log` file

### 5. Run tests

If `pytest` is installed:

```bash
python -m pytest -q tests/test_subscriber.py
```

If not, install it first:

```bash
pip install pytest
```

## Current status

- [x] ESP32 firmware for sniffing and feature extraction
- [x] MQTT feature publication
- [x] Python subscriber for inference
- [x] Reduced-feature training pipeline
- [x] Basic subscriber regression tests
- [ ] Full end-to-end validation with live traffic
- [ ] Training/evaluation on the full CICIDS2017 dataset workflow completion

## Known limitations

- No channel hopping: the ESP32 remains on the AP channel it is connected to.
- `allow_anonymous true` in the broker configuration is a lab convenience, not a production-safe setup.
- The feature set is intentionally reduced due to encrypted WiFi constraints.
- Model performance depends on the quality and completeness of the CICIDS2017 dataset used for training.

## License

This project currently has no explicit license assigned yet.