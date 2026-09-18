/*
 * IDS - ESP32-S3 sniffer promiscuo + calcolo feature di flusso + MQTT
 * =====================================================================
 *
 * Il dispositivo:
 *   1. Si connette a un AP WiFi (necessario per la modalità promiscua
 *      e per pubblicare via MQTT sullo stesso canale/rete)
 *   2. Attiva la modalità promiscua per catturare i frame 802.11 data
 *   3. Aggrega i frame in "flussi" (coppia di MAC address) in una
 *      finestra temporale
 *   4. Ogni PUBLISH_INTERVAL_MS calcola le feature statistiche di ogni
 *      flusso attivo e le pubblica via MQTT in JSON
 *
 * LIMITE IMPORTANTE (da citare nella relazione):
 * Su rete WiFi cifrata (WPA2/WPA3) il payload IP non è leggibile in
 * chiaro. Le feature qui calcolate sono quindi basate solo su header
 * 802.11 (MAC, lunghezza frame, RSSI, timing) — un sottoinsieme di
 * quelle di CICIDS2017. Il modello sul PC va addestrato SOLO su
 * queste feature, non sulle 78 originali.
 *
 * Inoltre: la modalità promiscua qui resta fissa sul canale dell'AP a
 * cui si è connessi (nessun channel hopping), quindi si vede solo il
 * traffico su quel canale.
 *
 * Librerie richieste (Library Manager Arduino IDE):
 *   - PubSubClient (Nick O'Leary)
 *   - ArduinoJson (Benoit Blanchon)
 */

#include <WiFi.h>
#include <esp_wifi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include "secrets.h"   // copia secrets.h.example -> secrets.h e inserisci i tuoi valori

// ---------------------------------------------------------------------
// Configurazione utente
// ---------------------------------------------------------------------
// WIFI_SSID, WIFI_PASSWORD, MQTT_BROKER e MQTT_PORT sono definiti in
// secrets.h (escluso da Git) per non committare credenziali per errore.

const char *MQTT_TOPIC    = "ids/esp32/features";
const char *MQTT_CLIENT_ID = "esp32-ids-sniffer";
const char *DEVICE_ID     = "esp32-s3-01";

const uint32_t PUBLISH_INTERVAL_MS = 5000;   // finestra di aggregazione flusso
const uint32_t FLOW_IDLE_TIMEOUT_MS = 15000; // scarta flussi inattivi da troppo
const uint8_t  MAX_FLOWS = 24;

// ---------------------------------------------------------------------
// Struttura frame 802.11 (header minimo, come da riferimento ESP-IDF)
// ---------------------------------------------------------------------

typedef struct {
    uint16_t frame_ctrl;
    uint16_t duration_id;
    uint8_t addr1[6];   // destinatario
    uint8_t addr2[6];   // mittente
    uint8_t addr3[6];
    uint16_t seq_ctrl;
    uint8_t payload[];
} wifi_ieee80211_packet_t;

// ---------------------------------------------------------------------
// Struttura per il tracking statistico di un flusso (Welford's algorithm
// per mean/varianza online, senza dover salvare tutti i campioni)
// ---------------------------------------------------------------------

struct FlowStats {
    bool active = false;
    uint8_t mac_a[6];
    uint8_t mac_b[6];

    uint32_t packet_count = 0;
    uint32_t total_bytes = 0;
    uint32_t first_seen_ms = 0;
    uint32_t last_seen_ms = 0;

    // statistiche lunghezza pacchetto (Welford)
    double len_mean = 0;
    double len_m2 = 0;

    // statistiche inter-arrival time (Welford)
    double iat_mean = 0;
    double iat_m2 = 0;
};

FlowStats flows[MAX_FLOWS];
portMUX_TYPE flowMux = portMUX_INITIALIZER_UNLOCKED;

WiFiClient wifiClient;
PubSubClient mqttClient(wifiClient);

uint32_t lastPublish = 0;

// ---------------------------------------------------------------------
// Utility MAC
// ---------------------------------------------------------------------

bool macEquals(const uint8_t *a, const uint8_t *b) {
    return memcmp(a, b, 6) == 0;
}

void macCopy(uint8_t *dst, const uint8_t *src) {
    memcpy(dst, src, 6);
}

// Ordina i due MAC in modo che la coppia (A,B) e (B,A) mappino sempre
// allo stesso flusso, indipendentemente dalla direzione del traffico.
void sortedPair(const uint8_t *mac1, const uint8_t *mac2,
                 uint8_t *lo, uint8_t *hi) {
    if (memcmp(mac1, mac2, 6) <= 0) {
        macCopy(lo, mac1);
        macCopy(hi, mac2);
    } else {
        macCopy(lo, mac2);
        macCopy(hi, mac1);
    }
}

// ---------------------------------------------------------------------
// Aggiornamento statistiche online (Welford)
// ---------------------------------------------------------------------

void welfordUpdate(double &mean, double &m2, uint32_t count, double newValue) {
    double delta = newValue - mean;
    mean += delta / (double)count;
    double delta2 = newValue - mean;
    m2 += delta * delta2;
}

double welfordStd(double m2, uint32_t count) {
    if (count < 2) return 0.0;
    return sqrt(m2 / (double)(count - 1));
}

// ---------------------------------------------------------------------
// Trova (o crea) lo slot di flusso per una coppia di MAC
// ---------------------------------------------------------------------

int findOrCreateFlow(const uint8_t *macSrc, const uint8_t *macDst) {
    uint8_t lo[6], hi[6];
    sortedPair(macSrc, macDst, lo, hi);

    int freeSlot = -1;
    for (int i = 0; i < MAX_FLOWS; i++) {
        if (flows[i].active) {
            if (macEquals(flows[i].mac_a, lo) && macEquals(flows[i].mac_b, hi)) {
                return i;
            }
        } else if (freeSlot == -1) {
            freeSlot = i;
        }
    }

    if (freeSlot != -1) {
        FlowStats &f = flows[freeSlot];
        f.active = true;
        macCopy(f.mac_a, lo);
        macCopy(f.mac_b, hi);
        f.packet_count = 0;
        f.total_bytes = 0;
        f.first_seen_ms = millis();
        f.last_seen_ms = f.first_seen_ms;
        f.len_mean = 0; f.len_m2 = 0;
        f.iat_mean = 0; f.iat_m2 = 0;
    }
    return freeSlot; // -1 se tabella piena, il pacchetto viene scartato
}

// ---------------------------------------------------------------------
// Registrazione di un pacchetto nel flusso corrispondente
// ---------------------------------------------------------------------

void registerPacket(const uint8_t *macSrc, const uint8_t *macDst, uint16_t len) {
    uint32_t now = millis();

    portENTER_CRITICAL(&flowMux);

    int idx = findOrCreateFlow(macSrc, macDst);
    if (idx < 0) {
        portEXIT_CRITICAL(&flowMux);
        return; // tabella piena, scartiamo (da monitorare: aumentare MAX_FLOWS se accade spesso)
    }

    FlowStats &f = flows[idx];

    if (f.packet_count > 0) {
        double iat = (double)(now - f.last_seen_ms);
        welfordUpdate(f.iat_mean, f.iat_m2, f.packet_count, iat);
    }

    f.packet_count++;
    f.total_bytes += len;
    f.last_seen_ms = now;
    welfordUpdate(f.len_mean, f.len_m2, f.packet_count, (double)len);

    portEXIT_CRITICAL(&flowMux);
}

// ---------------------------------------------------------------------
// Callback promiscuo (chiamata dal driver WiFi per ogni frame ricevuto)
// ---------------------------------------------------------------------

void IRAM_ATTR promiscuousRxCb(void *buf, wifi_promiscuous_pkt_type_t type) {
    if (type != WIFI_PKT_DATA) return; // interessano solo i frame dati

    wifi_promiscuous_pkt_t *pkt = (wifi_promiscuous_pkt_t *)buf;
    wifi_ieee80211_packet_t *ipkt = (wifi_ieee80211_packet_t *)pkt->payload;

    uint8_t frameType = (ipkt->frame_ctrl & 0x0C) >> 2;
    if (frameType != 2) return; // 2 = data frame

    uint16_t len = pkt->rx_ctrl.sig_len;
    registerPacket(ipkt->addr2, ipkt->addr1, len); // addr2 = sorgente, addr1 = destinatario
}

// ---------------------------------------------------------------------
// Pubblicazione MQTT delle feature di ogni flusso attivo, poi reset
// ---------------------------------------------------------------------

void publishFlows() {
    uint32_t now = millis();

    for (int i = 0; i < MAX_FLOWS; i++) {
        portENTER_CRITICAL(&flowMux);
        FlowStats fCopy = flows[i]; // copia rapida per uscire dalla sezione critica
        bool shouldReset = false;

        if (fCopy.active && fCopy.packet_count > 0) {
            shouldReset = true;
            flows[i].active = false; // libera lo slot per il prossimo flusso
        } else if (fCopy.active && (now - fCopy.last_seen_ms) > FLOW_IDLE_TIMEOUT_MS) {
            flows[i].active = false; // flusso morto senza pacchetti nella finestra, scartalo
        }
        portEXIT_CRITICAL(&flowMux);

        if (!shouldReset) continue;

        double durationSec = (double)(fCopy.last_seen_ms - fCopy.first_seen_ms) / 1000.0;
        if (durationSec <= 0) durationSec = (double)PUBLISH_INTERVAL_MS / 1000.0;

        StaticJsonDocument<384> doc;
        doc["device_id"] = DEVICE_ID;

        char macAStr[18], macBStr[18];
        snprintf(macAStr, sizeof(macAStr), "%02X:%02X:%02X:%02X:%02X:%02X",
                 fCopy.mac_a[0], fCopy.mac_a[1], fCopy.mac_a[2],
                 fCopy.mac_a[3], fCopy.mac_a[4], fCopy.mac_a[5]);
        snprintf(macBStr, sizeof(macBStr), "%02X:%02X:%02X:%02X:%02X:%02X",
                 fCopy.mac_b[0], fCopy.mac_b[1], fCopy.mac_b[2],
                 fCopy.mac_b[3], fCopy.mac_b[4], fCopy.mac_b[5]);
        doc["mac_a"] = macAStr;
        doc["mac_b"] = macBStr;

        // Nomi allineati a FEATURE_ORDER dello script Python subscriber
        doc["flow_duration"] = durationSec;
        doc["packet_count"] = fCopy.packet_count;
        doc["bytes_per_sec"] = (double)fCopy.total_bytes / durationSec;
        doc["packets_per_sec"] = (double)fCopy.packet_count / durationSec;
        doc["pkt_len_mean"] = fCopy.len_mean;
        doc["pkt_len_std"] = welfordStd(fCopy.len_m2, fCopy.packet_count);
        doc["iat_mean"] = fCopy.iat_mean;
        doc["iat_std"] = welfordStd(fCopy.iat_m2, fCopy.packet_count);

        char buffer[384];
        size_t n = serializeJson(doc, buffer);
        mqttClient.publish(MQTT_TOPIC, buffer, n);

        Serial.print("Pubblicato flusso: ");
        Serial.println(buffer);
    }
}

// ---------------------------------------------------------------------
// Connessione WiFi e MQTT
// ---------------------------------------------------------------------

void connectWiFi() {
    Serial.printf("Connessione a WiFi '%s'...\n", WIFI_SSID);
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

    while (WiFi.status() != WL_CONNECTED) {
        delay(500);
        Serial.print(".");
    }
    Serial.printf("\nConnesso. IP: %s, canale: %d\n",
                   WiFi.localIP().toString().c_str(), WiFi.channel());
}

void reconnectMqtt() {
    while (!mqttClient.connected()) {
        Serial.print("Connessione al broker MQTT...");
        if (mqttClient.connect(MQTT_CLIENT_ID)) {
            Serial.println(" ok");
        } else {
            Serial.printf(" fallita (rc=%d), riprovo tra 2s\n", mqttClient.state());
            delay(2000);
        }
    }
}

void startPromiscuousMode() {
    esp_wifi_set_promiscuous(true);
    esp_wifi_set_promiscuous_rx_cb(&promiscuousRxCb);
    Serial.println("Modalità promiscua attiva.");
}

// ---------------------------------------------------------------------
// Setup / loop
// ---------------------------------------------------------------------

void setup() {
    Serial.begin(115200);
    delay(1000);

    connectWiFi();

    mqttClient.setServer(MQTT_BROKER, MQTT_PORT);
    mqttClient.setBufferSize(512); // payload JSON più grande del default (256)
    reconnectMqtt();

    startPromiscuousMode();

    lastPublish = millis();
}

void loop() {
    if (!mqttClient.connected()) {
        reconnectMqtt();
    }
    mqttClient.loop();

    if (millis() - lastPublish >= PUBLISH_INTERVAL_MS) {
        publishFlows();
        lastPublish = millis();
    }
}
