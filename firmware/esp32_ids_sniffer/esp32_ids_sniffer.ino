/*
 * ESP32-S3 IDS Sniffer - CORRECTED ARCHITECTURE
 *
 * Pipeline:
 *   IEEE 802.11 promiscuous mode
 *           -> data-frame capture (ISR)
 *           -> FreeRTOS Queue
 *           -> Hash Table aggregation (Main Loop)
 *           -> 8 features (Float hardware precision)
 *           -> MQTT JSON
 */

#include <WiFi.h>
#include <esp_wifi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <math.h>
#include <string.h>

#include "secrets.h"

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

const char *MQTT_TOPIC = "ids/esp32/features";
const char *MQTT_CLIENT_ID = "esp32-ids-sniffer";
const char *DEVICE_ID = "esp32-s3-01";

const uint32_t AGGREGATION_WINDOW_MS = 5000;
const uint16_t MAX_FLOWS = 512;
const uint16_t QUEUE_SIZE = 1024; // Buffer capacity for incoming packets
const uint32_t MQTT_RECONNECT_DELAY_MS = 2000;

// ---------------------------------------------------------------------------
// Structures
// ---------------------------------------------------------------------------

typedef struct
{
    uint16_t frame_ctrl;
    uint16_t duration_id;
    uint8_t addr1[6];
    uint8_t addr2[6];
    uint8_t addr3[6];
    uint16_t seq_ctrl;
    uint8_t payload[];
} wifi_ieee80211_packet_t;

struct RawPacket
{
    uint8_t mac_a[6];
    uint8_t mac_b[6];
    uint16_t length;
    uint32_t timestamp_ms;
};

struct FlowStats
{
    bool active = false;
    uint8_t mac_a[6];
    uint8_t mac_b[6];
    uint32_t packet_count = 0;
    uint32_t total_bytes = 0;
    uint32_t first_seen_ms = 0;
    uint32_t last_seen_ms = 0;

    // FPU hardware (32-bit float)
    float len_mean = 0.0f;
    float len_m2 = 0.0f;
    float iat_mean = 0.0f;
    float iat_m2 = 0.0f;
};

// ---------------------------------------------------------------------------
// Global state
// ---------------------------------------------------------------------------

FlowStats flows[MAX_FLOWS];
QueueHandle_t packetQueue;

WiFiClient wifiClient;
PubSubClient mqttClient(wifiClient);

uint8_t esp32Mac[6] = {0};
uint32_t lastPublish = 0;

uint32_t droppedQueue = 0;
uint32_t droppedTable = 0;

// ---------------------------------------------------------------------------
// Math & Hash Utilities
// ---------------------------------------------------------------------------

void welfordUpdate(float &mean, float &m2, uint32_t count, float newValue)
{
    float delta = newValue - mean;
    mean += delta / (float)count;
    float delta2 = newValue - mean;
    m2 += delta * delta2;
}

float welfordStd(float m2, uint32_t count)
{
    if (count < 2)
        return 0.0f;
    // sqrtf usa l'accelerazione hardware
    return sqrtf(m2 / (float)(count - 1));
}

uint16_t hashMacs(const uint8_t *mac_a, const uint8_t *mac_b)
{
    uint32_t hash = 2166136261u;

    for (int i = 0; i < 6; i++)
    {
        hash ^= mac_a[i];
        hash *= 16777619u;
    }

    for (int i = 0; i < 6; i++)
    {
        hash ^= mac_b[i];
        hash *= 16777619u;
    }

    return (uint16_t)(hash % MAX_FLOWS);
}

// ---------------------------------------------------------------------------
// Promiscuous-mode callback (Wi-Fi driver task)
// ---------------------------------------------------------------------------

void IRAM_ATTR promiscuousRxCb(void *buf, wifi_promiscuous_pkt_type_t type)
{
    if (type != WIFI_PKT_DATA || buf == nullptr)
        return;

    wifi_promiscuous_pkt_t *pkt = (wifi_promiscuous_pkt_t *)buf;
    uint16_t frameLength = pkt->rx_ctrl.sig_len;

    if (frameLength < 24)
        return;

    wifi_ieee80211_packet_t *frame = (wifi_ieee80211_packet_t *)pkt->payload;
    if (((frame->frame_ctrl & 0x0C) >> 2) != 2)
        return;

    if (memcmp(frame->addr1, esp32Mac, 6) == 0 || memcmp(frame->addr2, esp32Mac, 6) == 0)
    {
        return;
    }

    RawPacket rp;
    rp.length = frameLength;
    rp.timestamp_ms = millis();

    // Order the MAC addresses to ensure consistent flow identification
    if (memcmp(frame->addr1, frame->addr2, 6) <= 0)
    {
        memcpy(rp.mac_a, frame->addr1, 6);
        memcpy(rp.mac_b, frame->addr2, 6);
    }
    else
    {
        memcpy(rp.mac_a, frame->addr2, 6);
        memcpy(rp.mac_b, frame->addr1, 6);
    }

    // Insert into FreeRTOS queue (non-blocking)
    if (xQueueSend(packetQueue, &rp, 0) != pdPASS)
    {
        droppedQueue++;
    }
}

// ---------------------------------------------------------------------------
// Main Processor (Consumer)
// ---------------------------------------------------------------------------

void processPacket(RawPacket *rp)
{
    uint16_t index = hashMacs(rp->mac_a, rp->mac_b);
    uint16_t start_index = index;

    // Linear probing Hash Table
    while (flows[index].active)
    {
        if (memcmp(flows[index].mac_a, rp->mac_a, 6) == 0 &&
            memcmp(flows[index].mac_b, rp->mac_b, 6) == 0)
        {
            break; // Trovato
        }
        index = (index + 1) % MAX_FLOWS;
        if (index == start_index)
        {
            droppedTable++; // Hash table full, drop the packet
            return;
        }
    }

    FlowStats &f = flows[index];

    if (!f.active)
    {
        f.active = true;
        memcpy(f.mac_a, rp->mac_a, 6);
        memcpy(f.mac_b, rp->mac_b, 6);
        f.packet_count = 0;
        f.total_bytes = 0;
        f.first_seen_ms = rp->timestamp_ms;
        f.len_mean = 0.0f;
        f.len_m2 = 0.0f;
        f.iat_mean = 0.0f;
        f.iat_m2 = 0.0f;
    }

    if (f.packet_count > 0)
    {
        float iat = (float)(rp->timestamp_ms - f.last_seen_ms) * 1000.0f;
        welfordUpdate(f.iat_mean, f.iat_m2, f.packet_count, iat);
    }

    f.packet_count++;
    f.total_bytes += rp->length;
    f.last_seen_ms = rp->timestamp_ms;

    welfordUpdate(f.len_mean, f.len_m2, f.packet_count, (float)rp->length);
}

// ---------------------------------------------------------------------------
// Publish
// ---------------------------------------------------------------------------

void publishFlows()
{
    StaticJsonDocument<512> doc;
    char buffer[512];
    char macAStr[18];
    char macBStr[18];

    bool publishedAny = false;

    for (int i = 0; i < MAX_FLOWS; ++i)
    {
        if (!flows[i].active)
            continue;

        FlowStats &f = flows[i];

        float flowDurationSec = (float)(f.last_seen_ms - f.first_seen_ms) / 1000.0f;
        float rateDurationSec = flowDurationSec;

        if (rateDurationSec <= 0.0f)
        {
            rateDurationSec = (float)AGGREGATION_WINDOW_MS / 1000.0f;
        }

        float bytesPerSec = (float)f.total_bytes / rateDurationSec;
        float packetsPerSec = (float)f.packet_count / rateDurationSec;
        float pktLenStd = welfordStd(f.len_m2, f.packet_count);
        float iatStd = welfordStd(f.iat_m2, f.packet_count);

        snprintf(macAStr, sizeof(macAStr), "%02X:%02X:%02X:%02X:%02X:%02X",
                 f.mac_a[0], f.mac_a[1], f.mac_a[2], f.mac_a[3], f.mac_a[4], f.mac_a[5]);
        snprintf(macBStr, sizeof(macBStr), "%02X:%02X:%02X:%02X:%02X:%02X",
                 f.mac_b[0], f.mac_b[1], f.mac_b[2], f.mac_b[3], f.mac_b[4], f.mac_b[5]);

        doc.clear();
        doc["device_id"] = DEVICE_ID;
        doc["mac_a"] = macAStr;
        doc["mac_b"] = macBStr;
        doc["flow_duration"] = flowDurationSec;
        doc["packet_count"] = f.packet_count;
        doc["bytes_per_sec"] = bytesPerSec;
        doc["packets_per_sec"] = packetsPerSec;
        doc["pkt_len_mean"] = f.len_mean;
        doc["pkt_len_std"] = pktLenStd;
        doc["iat_mean"] = f.iat_mean;
        doc["iat_std"] = iatStd;
        doc["window_ms"] = AGGREGATION_WINDOW_MS;

        size_t n = serializeJson(doc, buffer, sizeof(buffer));
        bool published = false;

        if (n > 0 && mqttClient.connected())
        {
            published = mqttClient.publish(MQTT_TOPIC, (const uint8_t *)buffer, n);
        }

        if (published)
        {
            f.active = false;
            publishedAny = true;
        }
        else
        {
            Serial.println("WARNING: MQTT publish failed; keeping flow for retry.");
        }
    }

    if (publishedAny)
    {
        Serial.printf("INFO: published pending flow window(s) successfully.\n");
    }

    if (droppedQueue > 0 || droppedTable > 0)
    {
        Serial.printf("WARNING: Dropped %lu packets (Queue full), %lu flows (Table full)\n",
                      (unsigned long)droppedQueue, (unsigned long)droppedTable);
        droppedQueue = 0;
        droppedTable = 0;
    }
}

// ---------------------------------------------------------------------------
// Network setup
// ---------------------------------------------------------------------------

void connectWiFi()
{
    Serial.printf("Connecting to WiFi '%s'...\n", WIFI_SSID);
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    while (WiFi.status() != WL_CONNECTED)
    {
        delay(500);
        Serial.print(".");
    }
    Serial.println();

    WiFi.macAddress(esp32Mac);
    Serial.printf("Connected. IP: %s, channel: %d\n", WiFi.localIP().toString().c_str(), WiFi.channel());
}

void reconnectMqtt()
{
    while (!mqttClient.connected())
    {
        Serial.printf("Connecting to MQTT broker %s:%u...\n", MQTT_BROKER, MQTT_PORT);

#ifdef MQTT_USER
#ifdef MQTT_PASS
        if (mqttClient.connect(MQTT_CLIENT_ID, MQTT_USER, MQTT_PASS))
        {
            Serial.println("MQTT connected with credentials.");
        }
        else
        {
            delay(MQTT_RECONNECT_DELAY_MS);
        }
#else
        if (mqttClient.connect(MQTT_CLIENT_ID))
        {
            Serial.println("MQTT connected anonymously.");
        }
        else
        {
            delay(MQTT_RECONNECT_DELAY_MS);
        }
#endif
#else
        if (mqttClient.connect(MQTT_CLIENT_ID))
        {
            Serial.println("MQTT connected anonymously.");
        }
        else
        {
            delay(MQTT_RECONNECT_DELAY_MS);
        }
#endif
    }
}

void startPromiscuousMode()
{
    esp_wifi_set_promiscuous_rx_cb(&promiscuousRxCb);
    esp_wifi_set_promiscuous(true);
    Serial.println("Promiscuous mode active.");
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

void setup()
{
    Serial.begin(115200);

    packetQueue = xQueueCreate(QUEUE_SIZE, sizeof(RawPacket));
    if (packetQueue == NULL)
    {
        Serial.println("FATAL ERROR: Fallimento allocazione coda FreeRTOS.");
        while (1)
            ;
    }

    for (uint16_t i = 0; i < MAX_FLOWS; ++i)
        flows[i].active = false;

    connectWiFi();
    mqttClient.setServer(MQTT_BROKER, MQTT_PORT);
    mqttClient.setBufferSize(512);
    reconnectMqtt();

    startPromiscuousMode();
    lastPublish = millis();
}

void loop()
{
    if (!mqttClient.connected())
        reconnectMqtt();
    mqttClient.loop();

    RawPacket rp;
    // Free the queue of packets and process them in the main loop to avoid doing heavy work in the ISR
    const uint16_t MAX_PACKETS_PER_LOOP = 256;

    uint16_t processed = 0;

    while (
        processed < MAX_PACKETS_PER_LOOP &&
        xQueueReceive(packetQueue, &rp, 0) == pdTRUE)
    {
        processPacket(&rp);
        processed++;
    }

    if (millis() - lastPublish >= AGGREGATION_WINDOW_MS)
    {
        publishFlows();
        lastPublish = millis();
    }
}