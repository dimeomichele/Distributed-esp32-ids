# IDS su ESP32 con classificazione ML (CICIDS2017)
 
Sistema di Intrusion Detection distribuito: un ESP32-S3 cattura il traffico
WiFi in modalità promiscua, calcola feature statistiche di flusso e le
invia via MQTT a un PC, dove un modello ML addestrato su CICIDS2017
classifica il traffico come benigno o come uno specifico tipo di attacco.
 
Progetto di tirocinio — [nome/corso/anno].
 
## Architettura
 
```
Traffico WiFi
      │  (frame 802.11)
      ▼
ESP32 — sniffing promiscuo
      │
      ▼
ESP32 — calcolo feature per flusso (Welford, finestra 5s)
      │  (JSON via MQTT)
      ▼
Broker MQTT (Mosquitto)
      │
      ▼
PC — modello ML (scikit-learn)
      │
      ▼
PC — log / alert
```
 
Vedi `docs/architettura.svg` per lo schema visivo completo.
 
**Nota importante**: su rete WiFi cifrata (WPA2/WPA3) l'ESP32 non può
leggere il payload IP, quindi le feature disponibili sono un sottoinsieme
ridotto rispetto alle 78 originali di CICIDS2017 (solo header 802.11:
MAC, lunghezza frame, timing). Il modello è addestrato solo su queste
8 feature, per coerenza tra training e inferenza reale.
 
## Struttura della repository
 
```
ids-esp32-project/
├── firmware/
│   └── esp32_ids_sniffer/
│       ├── esp32_ids_sniffer.ino
│       └── secrets.h.example      # copiare come secrets.h e compilare
├── ml/
│   ├── notebooks/training.ipynb
│   ├── train.py
│   ├── model.joblib
│   └── scaler.joblib
├── subscriber/
│   └── ids_mqtt_subscriber.py
├── docs/
│   ├── architettura.svg
│   └── relazione_tirocinio.pdf
└── tests/
    └── traffic_samples/
```
 
## Feature utilizzate
 
| Feature | Descrizione |
|---|---|
| `flow_duration` | durata del flusso in secondi |
| `packet_count` | numero di pacchetti nella finestra |
| `bytes_per_sec` | byte totali / durata |
| `packets_per_sec` | pacchetti totali / durata |
| `pkt_len_mean` | lunghezza media dei pacchetti |
| `pkt_len_std` | deviazione standard della lunghezza |
| `iat_mean` | inter-arrival time medio |
| `iat_std` | deviazione standard dell'inter-arrival time |
 
## Setup
 
### 1. Firmware ESP32
 
Requisiti: Arduino IDE, board ESP32-S3, librerie `PubSubClient` e `ArduinoJson`.
 
1. Copiare `firmware/esp32_ids_sniffer/secrets.h.example` in `secrets.h`
   e inserire SSID/password WiFi e IP del broker MQTT.
2. Aprire `esp32_ids_sniffer.ino` in Arduino IDE, selezionare la board
   ESP32-S3 corretta e caricare.
3. Aprire il Serial Monitor (115200 baud) per verificare la connessione.
### 2. Broker MQTT
 
```bash
# Linux
sudo apt install mosquitto mosquitto-clients
 
# avvio con configurazione custom (listener su rete locale)
mosquitto -c mosquitto.conf -v
```
 
Verifica rapida senza hardware:
```bash
mosquitto_sub -h localhost -t ids/esp32/features
mosquitto_pub -h localhost -t ids/esp32/features -m '{"test":1}'
```
 
### 3. Training del modello (PC)
 
```bash
pip install -r requirements.txt
python ml/train.py --dataset ml/data/ --output ml/model.joblib
```
 
Il dataset CICIDS2017 va scaricato separatamente da
[unb.ca/cic/datasets/ids-2017.html](https://www.unb.ca/cic/datasets/ids-2017.html)
e posizionato in `ml/data/` (escluso dal repo per dimensione).
 
### 4. Subscriber + inferenza (PC)
 
```bash
pip install paho-mqtt scikit-learn joblib pandas
python subscriber/ids_mqtt_subscriber.py
```
 
Gli alert vengono scritti su console e su `ids_alerts.log`.
 
## Stato del progetto
 
- [x] Architettura definita
- [x] Firmware ESP32 (sniffing + feature + MQTT)
- [x] Subscriber Python + inferenza
- [x] Setup broker MQTT
- [ ] Preprocessing CICIDS2017 e riduzione alle 8 feature
- [ ] Training e valutazione del modello
- [ ] Test end-to-end con traffico reale
- [ ] Test con traffico d'attacco simulato
## Limiti noti
 
- Nessun channel hopping: l'ESP32 resta sul canale dell'AP a cui è connesso.
- `allow_anonymous true` nel broker MQTT è una semplificazione per il
  laboratorio isolato, non adatta a un ambiente di produzione.
- Feature ridotte rispetto al dataset originale per i vincoli di una
  rete cifrata (vedi sezione Architettura).
## Licenza
 
[da definire]
 
