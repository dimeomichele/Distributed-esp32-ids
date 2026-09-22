# ESP32 IDS with ML Classification (CICIDS2017)

A distributed Intrusion Detection System: an ESP32-S3 captures WiFi
traffic in promiscuous mode, computes statistical flow features, and
sends them via MQTT to a PC, where a machine learning model trained on
CICIDS2017 classifies the traffic as benign or as a specific type of
attack.

Internship project — [name/course/year].

## Architecture

```
WiFi traffic
      │  (802.11 frames)
      ▼
ESP32 — promiscuous sniffing
      │
      ▼
ESP32 — per-flow feature computation (Welford, 5s window)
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

See `docs/architettura.svg` for the full visual diagram.

**Important note**: on an encrypted WiFi network (WPA2/WPA3) the ESP32
cannot read the IP payload, so the available features are a reduced
subset of the original 78 CICIDS2017 features (802.11 header data
only: MAC addresses, frame length, timing). The model is trained only
on these 8 features, to keep training and real-world inference
consistent.

## Repository structure

```
ids-esp32-project/
├── firmware/
│   └── esp32_ids_sniffer/
│       ├── esp32_ids_sniffer.ino
│       └── secrets.h.example      # copy as secrets.h and fill in
├── ml/
│   ├── data/
│   ├── notebooks/training.ipynb
│   ├── train.py
│   ├── model.keras
│   ├── scaler.joblib
│   └── label_encoder.joblib
├── subscriber/
│   └── ids_mqtt_subscriber.py
├── docs/
│   ├── architettura.svg
│   └── relazione_tirocinio.pdf
├── tests/
│   └── traffic_samples/
├── .gitignore
├── requirements.txt
└── README.md
```

## Features used

| Feature | Description |
|---|---|
| `flow_duration` | flow duration in seconds |
| `packet_count` | number of packets in the window |
| `bytes_per_sec` | total bytes / duration |
| `packets_per_sec` | total packets / duration |
| `pkt_len_mean` | mean packet length |
| `pkt_len_std` | standard deviation of packet length |
| `iat_mean` | mean inter-arrival time |
| `iat_std` | standard deviation of inter-arrival time |

## Setup

### 1. ESP32 firmware

Requirements: Arduino IDE, ESP32-S3 board, `PubSubClient` and
`ArduinoJson` libraries.

1. Copy `firmware/esp32_ids_sniffer/secrets.h.example` to `secrets.h`
   and fill in your WiFi SSID/password and MQTT broker IP.
2. Open `esp32_ids_sniffer.ino` in the Arduino IDE, select the correct
   ESP32-S3 board, and upload.
3. Open the Serial Monitor (115200 baud) to check the connection.

### 2. MQTT broker

```bash
# Linux
sudo apt install mosquitto mosquitto-clients

# start with a custom config (listener open on the local network)
mosquitto -c mosquitto.conf -v
```

Quick test without hardware:
```bash
mosquitto_sub -h localhost -t ids/esp32/features
mosquitto_pub -h localhost -t ids/esp32/features -m '{"test":1}'
```

### 3. Model training (PC)

Trains a Keras MLP (TensorFlow) on the 8 reduced features.

```bash
pip install -r requirements.txt
python ml/train.py --dataset ml/data/ --output ml/model.keras
```

This produces `model.keras`, `scaler.joblib`, `label_encoder.joblib`,
a confusion matrix image, and a training curves image (loss/accuracy
per epoch) — all useful for the report.

The CICIDS2017 dataset must be downloaded separately from
[unb.ca/cic/datasets/ids-2017.html](https://www.unb.ca/cic/datasets/ids-2017.html)
and placed in `ml/data/` (excluded from the repo due to its size).

### 4. Subscriber + inference (PC)

```bash
pip install -r requirements.txt
python subscriber/ids_mqtt_subscriber.py
```

Alerts are written to the console and to `ids_alerts.log`.

## Project status

- [x] Architecture defined
- [x] ESP32 firmware (sniffing + features + MQTT)
- [x] Python subscriber + inference
- [x] MQTT broker setup
- [ ] CICIDS2017 preprocessing and reduction to the 8 features
- [ ] Model training and evaluation
- [ ] End-to-end test with real traffic
- [ ] Test with simulated attack traffic

## Known limitations

- No channel hopping: the ESP32 stays on the channel of the AP it is
  connected to.
- `allow_anonymous true` in the MQTT broker config is a simplification
  for an isolated lab setup, not suitable for a production environment.
- Reduced feature set compared to the original dataset, due to the
  constraints of an encrypted network (see Architecture section).

## License

[to be defined]
