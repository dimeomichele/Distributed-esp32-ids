# ESP32 IDS with ML Classification (CICIDS2017)

A distributed Intrusion Detection System: an ESP32-S3 captures WiFi
traffic in promiscuous mode, computes statistical flow features, and
sends them via MQTT to a PC, where a machine learning model trained on
CICIDS2017 classifies the traffic as benign or as a specific type of
attack.

Internship project — 2026 UNISA.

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
PC — ML model (TensorFlow/Keras)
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
│   ├── notebooks/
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
│   └── test_subscriber.py
├── mosquitto.conf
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

### 1. Python environment

TensorFlow requires a supported Python version on Windows. This project has
been tested with Python 3.12. Python 3.14 is not supported by the installed
TensorFlow build.

Create and activate a virtual environment, then install the dependencies:

```powershell
& "C:/Python312/python.exe" -m venv .venv
& ".venv/Scripts/Activate.ps1"
python -m pip install -r requirements.txt
```

Use the same environment for training, testing, and the subscriber:

```powershell
python -m pytest -q
```

### 2. ESP32 firmware

Requirements: Arduino IDE, ESP32-S3 board, `PubSubClient` and
`ArduinoJson` libraries.

1. Copy `firmware/esp32_ids_sniffer/secrets.h.example` to
   `firmware/esp32_ids_sniffer/secrets.h`.
2. Set `WIFI_SSID`, `WIFI_PASSWORD`, and `MQTT_BROKER` in `secrets.h`.
   `MQTT_BROKER` must be the PC's WiFi/LAN IPv4 address, not `localhost`.
   The ESP32 and PC must be connected to the same network.
3. Open `esp32_ids_sniffer.ino` in the Arduino IDE, select the correct
   ESP32-S3 board, and upload.
4. Open the Serial Monitor at 115200 baud. A successful MQTT connection
   reports `Connecting to MQTT broker ...` followed by `ok`.

### 3. MQTT broker

```bash
# Linux
sudo apt install mosquitto mosquitto-clients

# Windows PowerShell, from the project root
& "C:/Program Files/Mosquitto/mosquitto.exe" -c ".\mosquitto.conf" -v

# Linux
mosquitto -c mosquitto.conf -v
```

The included `mosquitto.conf` listens on all IPv4 interfaces on port 1883
and allows anonymous access for local development. Restrict port 1883 with a
firewall or configure authentication before using this outside a lab network.

Quick test without hardware:
```bash
mosquitto_sub -h <PC_LAN_IP> -p 1883 -t ids/esp32/features
mosquitto_pub -h <PC_LAN_IP> -p 1883 -t ids/esp32/features -m '{"test":1}'
```

On Windows, replace `<PC_LAN_IP>` with the WiFi IPv4 address shown by
`ipconfig` or `Get-NetIPAddress`. For example: `192.168.1.4`.

### 4. Model training (PC)

Trains a Keras MLP (TensorFlow) on the 8 reduced features.

```bash
python ml/train.py --dataset ml/data/ --output ml/model.keras
```

This produces `model.keras`, `scaler.joblib`, `label_encoder.joblib`,
a confusion matrix image, and a training-curves image (loss/accuracy per
epoch). Use the generated scaler and label encoder together with the model;
they must not be replaced independently.

The CICIDS2017 dataset must be downloaded separately from
[unb.ca/cic/datasets/ids-2017.html](https://www.unb.ca/cic/datasets/ids-2017.html)
and placed in `ml/data/` (excluded from the repo due to its size).

### 5. Subscriber + inference (PC)

```bash
python subscriber/ids_mqtt_subscriber.py
```

Alerts are written to the console and to `ids_alerts.log`.

## Project status

- [x] Architecture defined
- [x] ESP32 firmware (sniffing + features + MQTT)
- [x] Python subscriber + inference
- [x] MQTT broker setup
- [x] CICIDS2017 preprocessing and reduction to the 8 features
- [x] Model training and evaluation
- [ ] End-to-end test with real ESP32 traffic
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
