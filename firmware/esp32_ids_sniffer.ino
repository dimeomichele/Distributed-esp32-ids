/*
 * IDS - ESP32-S3 promiscuous sniffer + flow feature computation + MQTT
 * =====================================================================
 *
 * The device:
 *   1. Connects to a WiFi AP (required for promiscuous mode and sending
 *      data over MQTT on the same channel/network)
 *   2. Enables promiscuous mode to capture 802.11 data frames
 *   3. Aggregates frames into "flows" (a pair of MAC addresses) in a
 *      time window
 *   4. Every PUBLISH_INTERVAL_MS computes the statistical features of each
 *      active flow and publishes them via MQTT in JSON
 *
 * IMPORTANT LIMITATION (to mention in the report):
 * On encrypted WiFi networks (WPA2/WPA3), the IP payload is not readable
 * in clear text. The features computed here are therefore based only on the
 * 802.11 header (MAC addresses, frame length, RSSI, timing) — a subset of
 * the CICIDS2017 features. The model on the PC must be trained ONLY on these
 * features, not on the original 78.
 *
 * Also: the promiscuous mode here stays fixed on the AP channel to which the
 * device is connected (no channel hopping), so it only sees traffic on that
 * channel.
 *
 * Required libraries (Arduino IDE Library Manager):
 *   - PubSubClient (Nick O'Leary)
 *   - ArduinoJson (Benoit Blanchon)
 */

#include <WiFi.h>
#include <esp_wifi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include "secrets.h"   // copy secrets.h.example -> secrets.h and enter your values

// ---------------------------------------------------------------------
// User configuration
// ---------------------------------------------------------------------
// WIFI_SSID, WIFI_PASSWORD, MQTT_BROKER, and MQTT_PORT are defined in
// secrets.h (excluded from Git) to avoid committing credentials by mistake.

const char *MQTT_TOPIC    = "ids/esp32/features";
const char *MQTT_CLIENT_ID = "esp32-ids-sniffer";
const char *DEVICE_ID     = "esp32-s3-01";

const uint32_t PUBLISH_INTERVAL_MS = 5000;   // flow aggregation window
const uint32_t FLOW_IDLE_TIMEOUT_MS = 15000; // scarta flussi inattivi da troppo
const uint8_t  MAX_FLOWS = 24;

// ---------------------------------------------------------------------
// 802.11 frame structure (minimal header, as per ESP-IDF reference)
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
// Structure for online flow statistics tracking (Welford's algorithm for
// running mean/variance without storing all samples)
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

// Order the two MAC addresses so that the pair (A,B) and (B,A) always map
// to the same flow, regardless of traffic direction.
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
// Online statistics update (Welford)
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
// Find (or create) the flow slot for a MAC pair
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
    return freeSlot; // -1 if the table is full, the packet is dropped
}

// ---------------------------------------------------------------------
// Register a packet in the corresponding flow
// ---------------------------------------------------------------------

void registerPacket(const uint8_t *macSrc, const uint8_t *macDst, uint16_t len) {
    uint32_t now = millis();

    portENTER_CRITICAL(&flowMux);

    int idx = findOrCreateFlow(macSrc, macDst);
    if (idx < 0) {
        portEXIT_CRITICAL(&flowMux);
        return; // flow table full, drop packet (monitor this: increase MAX_FLOWS if it happens often)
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
// Promiscuous callback (called by the WiFi driver for each received frame)
// ---------------------------------------------------------------------

void IRAM_ATTR promiscuousRxCb(void *buf, wifi_promiscuous_pkt_type_t type) {
    if (type != WIFI_PKT_DATA) return; // only data frames are relevant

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
        FlowStats fCopy = flows[i]; // quick copy to exit the critical section
        bool shouldReset = false;

        if (fCopy.active && fCopy.packet_count > 0) {
            shouldReset = true;
            flows[i].active = false; // release the slot for the next flow
        } else if (fCopy.active && (now - fCopy.last_seen_ms) > FLOW_IDLE_TIMEOUT_MS) {
            flows[i].active = false; // dead flow without packets in the window, discard it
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

        // Names aligned with FEATURE_ORDER in the Python subscriber script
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

        Serial.print("Published flow: ");
        Serial.println(buffer);
    }
}

// ---------------------------------------------------------------------
// WiFi and MQTT connection
// ---------------------------------------------------------------------

void connectWiFi() {
    Serial.printf("Connecting to WiFi '%s'...\n", WIFI_SSID);
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

    while (WiFi.status() != WL_CONNECTED) {
        delay(500);
        Serial.print(".");
    }
    Serial.printf("\nConnected. IP: %s, channel: %d\n",
                   WiFi.localIP().toString().c_str(), WiFi.channel());
}

void reconnectMqtt() {
    while (!mqttClient.connected()) {
        Serial.print("Connecting to MQTT broker...");
        if (mqttClient.connect(MQTT_CLIENT_ID)) {
            Serial.println(" ok");
        } else {
            Serial.printf(" failed (rc=%d), retrying in 2s\n", mqttClient.state());
            delay(2000);
        }
    }
}

void startPromiscuousMode() {
    esp_wifi_set_promiscuous(true);
    esp_wifi_set_promiscuous_rx_cb(&promiscuousRxCb);
    Serial.println("Promiscuous mode active.");
}

// ---------------------------------------------------------------------
// Setup / loop
// ---------------------------------------------------------------------

void setup() {
    Serial.begin(115200);
    delay(1000);

    connectWiFi();

    mqttClient.setServer(MQTT_BROKER, MQTT_PORT);
    mqttClient.setBufferSize(512); // JSON payload larger than the default (256)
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
