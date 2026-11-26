#include <WiFi.h>
#include <esp_wifi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <math.h>
#include <string.h>

#include "secrets.h"
#include "model_data.h"
#include <ArduTFLite.h>
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// ---------- Configuration ----------

constexpr char MQTT_TOPIC[] = "ids/esp32/features";
constexpr char MQTT_CLIENT_ID[] = "esp32-ids-split";
constexpr char DEVICE_ID[] = "esp32-s3-01";

constexpr uint32_t WINDOW_MS = 5000;
constexpr uint32_t MQTT_RETRY_MS = 2000;
constexpr uint8_t MAX_FLOWS = 24;
constexpr size_t FEATURE_COUNT = 8;
constexpr size_t ACTIVATION_COUNT = 64;
constexpr size_t ARENA_SIZE = 64 * 1024;
constexpr size_t MQTT_BUFFER_SIZE = 1536;

uint8_t tensorArena[ARENA_SIZE];

tflite::MicroMutableOpResolver<2> resolver;
const tflite::Model *edgeModel = nullptr;
tflite::MicroInterpreter *interpreter = nullptr;
TfLiteTensor *inputTensor = nullptr;
TfLiteTensor *outputTensor = nullptr;

WiFiClient wifiClient;
PubSubClient mqttClient(wifiClient);

uint8_t esp32Mac[6] = {};
uint32_t lastPublish = 0;
uint32_t lastMqttAttempt = 0;

volatile uint32_t droppedPackets = 0;
volatile uint32_t malformedFrames = 0;
volatile uint32_t publishFailures = 0;

portMUX_TYPE flowMux = portMUX_INITIALIZER_UNLOCKED;

struct PublishStats {
  uint32_t dropped = 0;
  uint32_t malformed = 0;
  uint32_t failed = 0;
};

// ---------- Flow statistics ----------

struct FlowStats {
  bool active = false;
  uint8_t mac_a[6] = {};
  uint8_t mac_b[6] = {};

  uint32_t packet_count = 0;
  uint32_t total_bytes = 0;
  uint32_t first_seen_ms = 0;
  uint32_t last_seen_ms = 0;

  double len_mean = 0.0;
  double len_m2 = 0.0;

  double iat_mean = 0.0;
  double iat_m2 = 0.0;
  uint32_t iat_count = 0;
};

FlowStats flows[MAX_FLOWS];

// ---------- Utilities ----------

bool macEquals(const uint8_t *a, const uint8_t *b) {
  return memcmp(a, b, 6) == 0;
}

void macCopy(uint8_t *dst, const uint8_t *src) {
  memcpy(dst, src, 6);
}

void macToString(const uint8_t *mac, char *out, size_t size) {
  snprintf(out, size, "%02X:%02X:%02X:%02X:%02X:%02X",
           mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);
}

// Sorts two MAC addresses and stores the lower and higher in lo and hi.
void sortedPair(const uint8_t *a, const uint8_t *b, uint8_t *lo, uint8_t *hi) {
  if (memcmp(a, b, 6) <= 0) {
    macCopy(lo, a);
    macCopy(hi, b);
  } else {
    macCopy(lo, b);
    macCopy(hi, a);
  }
}

// Updates the running mean and sum of squared deviations using Welford's algorithm.
void welfordUpdate(double &mean, double &m2, uint32_t count, double value) {
  double delta = value - mean;
  mean += delta / count;
  m2 += delta * (value - mean);
}

double welfordStd(double m2, uint32_t count) {
  return count < 2 ? 0.0 : sqrt(m2 / (count - 1));
}

void resetFlow(FlowStats &f, const uint8_t *a, const uint8_t *b) {
  f = FlowStats{};
  sortedPair(a, b, f.mac_a, f.mac_b);
  f.active = true;
  f.first_seen_ms = f.last_seen_ms = millis();
}

void updateFlowMetrics(FlowStats &f, uint32_t now, uint16_t length) {
  if (f.packet_count > 0) {
    const double iat = (double)(now - f.last_seen_ms) * 1000.0;
    ++f.iat_count;
    welfordUpdate(f.iat_mean, f.iat_m2, f.iat_count, iat);
  }

  ++f.packet_count;
  f.total_bytes += length;
  f.last_seen_ms = now;

  welfordUpdate(f.len_mean, f.len_m2, f.packet_count, (double)length);
}

// ---------- Flow aggregation ----------

// Must be called while flowMux is held.
int findOrCreateFlow(const uint8_t *src, const uint8_t *dst) {
  uint8_t lo[6], hi[6];
  sortedPair(src, dst, lo, hi);

  int freeSlot = -1;

  for (int i = 0; i < MAX_FLOWS; ++i) {
    if (!flows[i].active) {
      if (freeSlot < 0) freeSlot = i;
      continue;
    }

    if (macEquals(flows[i].mac_a, lo) && macEquals(flows[i].mac_b, hi)) {
      return i;
    }
  }

  if (freeSlot < 0) {
    ++droppedPackets;
    return -1;
  }

  resetFlow(flows[freeSlot], lo, hi);
  return freeSlot;
}

// Registers a packet, acquiring flowMux before accessing shared flow state.
void registerPacket(const uint8_t *src, const uint8_t *dst, uint16_t length) {
  if (!length) return;

  const uint32_t now = millis();

  portENTER_CRITICAL(&flowMux);

  int index = findOrCreateFlow(src, dst);
  if (index >= 0) {
    updateFlowMetrics(flows[index], now, length);
  }

  portEXIT_CRITICAL(&flowMux);
}

// ---------- Wi-Fi promiscuous capture ----------

struct WifiHeader {
  uint16_t frame_ctrl;
  uint16_t duration_id;
  uint8_t addr1[6];
  uint8_t addr2[6];
  uint8_t addr3[6];
  uint16_t seq_ctrl;
  uint8_t payload[];
};

// Determines the source and destination MAC addresses based on the ToDS and FromDS flags.
void getFrameEndpoints(struct WifiHeader &frame, bool toDS, bool fromDS, const uint8_t *&src, const uint8_t *&dst) {
  if (!toDS && !fromDS) {
    src = frame.addr2;
    dst = frame.addr1;
    return;
  }

  if (toDS) {
    src = frame.addr2;
    dst = frame.addr3;
    return;
  }

  src = frame.addr3;
  dst = frame.addr1;
}

// Callback function for Wi-Fi promiscuous mode. It processes incoming packets and registers them for flow statistics.
void IRAM_ATTR promiscuousRxCb(
  void *buf, wifi_promiscuous_pkt_type_t type) {
  if (type != WIFI_PKT_DATA || buf == nullptr) return;

  auto *pkt = (wifi_promiscuous_pkt_t *)buf;
  if (pkt->rx_ctrl.sig_len < 24) {
    ++malformedFrames;
    return;
  }

  auto *frame = (WifiHeader *)pkt->payload;
  const uint16_t fc = frame->frame_ctrl;

  // Frame type: data = 2.
  if (((fc >> 2) & 0x03) != 2) return;

  const bool toDS = (fc & (1U << 8)) != 0;
  const bool fromDS = (fc & (1U << 9)) != 0;

  // WDS frames use four addresses; not supported here.
  if (toDS && fromDS) return;

  const uint8_t *src;
  const uint8_t *dst;
  getFrameEndpoints(*frame, toDS, fromDS, src, dst);

  if (macEquals(src, esp32Mac) || macEquals(dst, esp32Mac)) return;

  registerPacket(src, dst, pkt->rx_ctrl.sig_len);
}

// ---------- TensorFlow Lite Micro ----------

bool setupEdgeModel() {
  resolver.AddFullyConnected();
  resolver.AddRelu();

  edgeModel = tflite::GetModel(g_split_edge_model);
  if (!edgeModel || edgeModel->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("ERROR: incompatible TFLite model/schema.");
    return false;
  }

  interpreter = new tflite::MicroInterpreter(
    edgeModel, resolver, tensorArena, ARENA_SIZE);

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("ERROR: AllocateTensors failed.");
    return false;
  }

  inputTensor = interpreter->input(0);
  outputTensor = interpreter->output(0);

  if (!inputTensor || !outputTensor || inputTensor->type != kTfLiteFloat32 || outputTensor->type != kTfLiteFloat32 || inputTensor->bytes != FEATURE_COUNT * sizeof(float) || outputTensor->bytes != ACTIVATION_COUNT * sizeof(float)) {
    Serial.println("ERROR: unexpected TFLite tensor type/shape.");
    return false;
  }

  Serial.printf("Edge model ready: input=%d bytes, output=%d bytes\n",
                inputTensor->bytes, outputTensor->bytes);
  return true;
}

// ---------- MQTT ----------

bool tryConnectMqtt() {
  if (mqttClient.connected()) return true;

  const uint32_t now = millis();
  if (now - lastMqttAttempt < MQTT_RETRY_MS) return false;
  lastMqttAttempt = now;

  Serial.printf("Connecting MQTT %s:%u...\n",
                MQTT_BROKER, MQTT_PORT);

  if (mqttClient.connect(MQTT_CLIENT_ID)) {
    Serial.println("MQTT connected.");
    return true;
  }

  Serial.printf("MQTT connection failed: rc=%d\n",
                mqttClient.state());
  return false;
}

// ---------- Split inference and publication ----------

bool inferAndPublish(const FlowStats &f) {
  double duration =
    (double)(f.last_seen_ms - f.first_seen_ms) / 1000.0;

  // Use the nominal window whenever the observed flow duration is zero.
  if (duration <= 0.0) duration = WINDOW_MS / 1000.0;

  const double features[FEATURE_COUNT] = {
    duration,
    (double)f.packet_count,
    (double)f.total_bytes / duration,
    (double)f.packet_count / duration,
    f.len_mean,
    welfordStd(f.len_m2, f.packet_count),
    f.iat_mean,
    welfordStd(f.iat_m2, f.iat_count)
  };

  for (size_t i = 0; i < FEATURE_COUNT; ++i) {
    if (!isfinite(features[i])) return false;
    inputTensor->data.f[i] = (float)features[i];
  }

  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("ERROR: TFLite Invoke failed.");
    return false;
  }

  if (!mqttClient.connected()) return false;

  StaticJsonDocument<1536> doc;
  doc["inference_layer"] = 1;
  doc["device_id"] = DEVICE_ID;

  char macA[18], macB[18];
  macToString(f.mac_a, macA, sizeof(macA));
  macToString(f.mac_b, macB, sizeof(macB));

  doc["mac_a"] = macA;
  doc["mac_b"] = macB;
  doc["window_ms"] = WINDOW_MS;
  doc["activation_size"] = ACTIVATION_COUNT;

  JsonArray activation = doc["activation"].to<JsonArray>();

  for (size_t i = 0; i < ACTIVATION_COUNT; ++i) {
    const float value = outputTensor->data.f[i];
    if (!isfinite(value))return false;
    activation.add(value);
  }

  char buffer[MQTT_BUFFER_SIZE];
  const size_t n = serializeJson(doc, buffer, sizeof(buffer));

  if (n == 0 || n >= sizeof(buffer)) {
    Serial.println("ERROR: JSON serialization failed/truncated.");
    return false;
  }

  if (!mqttClient.publish(MQTT_TOPIC, (const uint8_t *)buffer, n)) {
    Serial.println("ERROR: MQTT publish failed.");
    return false;
  }

  Serial.printf("Layer 1 published: %u activations\n", (unsigned)ACTIVATION_COUNT);
  return true;
}

// ---------- Window processing ----------

PublishStats collectAndResetCounters() {
  PublishStats stats;

  portENTER_CRITICAL(&flowMux);
  stats = { droppedPackets, malformedFrames, publishFailures };
  droppedPackets = malformedFrames = publishFailures = 0;
  portEXIT_CRITICAL(&flowMux);

  return stats;
}

void publishFlows() {
  for (int i = 0; i < MAX_FLOWS; ++i) {
    FlowStats copy;
    bool valid = false;

    portENTER_CRITICAL(&flowMux);
    if (flows[i].active && flows[i].packet_count > 0) {
      copy = flows[i];
      flows[i].active = false;
      valid = true;
    }
    portEXIT_CRITICAL(&flowMux);

    if (valid && !inferAndPublish(copy)) {
      portENTER_CRITICAL(&flowMux);
      ++publishFailures;
      portEXIT_CRITICAL(&flowMux);
    }
  }

  const PublishStats stats = collectAndResetCounters();
  if (stats.dropped) Serial.printf("WARNING: flow-table capacity exceeded: %lu\n", (unsigned long)stats.dropped);
  if (stats.malformed) Serial.printf("INFO: malformed frames: %lu\n", (unsigned long)stats.malformed);
  if (stats.failed) Serial.printf("WARNING: inference/publication failures: %lu\n", (unsigned long)stats.failed);
}

// ---------- Wi-Fi and setup ----------

bool connectWiFi() {
  WiFi.persistent(false); 
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false); 
  WiFi.setAutoReconnect(true);

  WiFi.onEvent([](WiFiEvent_t, WiFiEventInfo_t info) {
    Serial.printf("Wi-Fi disconnected, reason = %d\n", info.wifi_sta_disconnected.reason);
  },
  ARDUINO_EVENT_WIFI_STA_DISCONNECTED);

  for (int attempt = 1; attempt <= 5; ++attempt) {
    if (attempt > 1) {
      WiFi.disconnect();  // close the association, without turning off the radio
      delay(1000);
    }
    Serial.printf("Connected to '%s' (try %d)...\n", WIFI_SSID, attempt);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

    const uint32_t start = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - start < 15000) {
      delay(500);
      Serial.print(".");
    }
    if (WiFi.status() == WL_CONNECTED) break;
  }

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("\Connection failed, restarting.");
    ESP.restart();
  }

  WiFi.macAddress(esp32Mac);
  Serial.printf("\nConnected: IP=%s channel=%d MAC=%s\n", WiFi.localIP().toString().c_str(), WiFi.channel(), WiFi.macAddress().c_str());
  return true;
}

// Prints memory statistics at startup.
void printMemoryStats() {
  Serial.println("\n===== MEMORY STATS =====");
  Serial.printf("Free heap:      %u bytes\n", (unsigned)ESP.getFreeHeap());
  Serial.printf("Minimum free:   %u bytes\n", (unsigned)ESP.getMinFreeHeap());
  Serial.printf("Largest block:  %u bytes\n", (unsigned)ESP.getMaxAllocHeap());
  Serial.printf("Free PSRAM:     %u bytes\n", (unsigned)ESP.getFreePsram());
  Serial.printf("Total PSRAM:    %u bytes\n", (unsigned)ESP.getPsramSize());
  Serial.printf("Model size: %u byte\n", sizeof(g_split_edge_model));
  Serial.printf("Tensor arena:   %u bytes\n", (unsigned)ARENA_SIZE);
  Serial.println("========================\n");
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  connectWiFi();

  mqttClient.setServer(MQTT_BROKER, MQTT_PORT);
  mqttClient.setBufferSize(MQTT_BUFFER_SIZE);

  if (!setupEdgeModel()) {
    Serial.println("FATAL: edge model initialization failed.");
    while (true) delay(1000);
  }

  tryConnectMqtt();

  if (esp_wifi_set_promiscuous_rx_cb(promiscuousRxCb) != ESP_OK || esp_wifi_set_promiscuous(true) != ESP_OK) {
    Serial.println("FATAL: unable to enable promiscuous mode.");
    while (true) delay(1000);
  }

  lastPublish = millis();
  Serial.println("ESP32 split-inference IDS started.");
  printMemoryStats();
}

void loop() {
  tryConnectMqtt();
  mqttClient.loop();

  const uint32_t now = millis();

  if (now - lastPublish >= WINDOW_MS) {
    publishFlows();

    // Advance by whole windows, avoiding cumulative drift.
    lastPublish += ((now - lastPublish) / WINDOW_MS) * WINDOW_MS;
  }

  delay(1);
}