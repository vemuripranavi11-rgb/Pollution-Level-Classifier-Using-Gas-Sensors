#include <MicroTFLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"

// WiFi and MQTT
#include <WiFi.h>
#include <PubSubClient.h>

// -------------------- ML Globals --------------------
const int kTensorArenaSize = 40 * 1024;
uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// Sliding window: 10 timesteps × 12 features
float window[10][12] = {0};

// -------------------- Pins --------------------
const int LED_GOOD = 25;
const int LED_MODERATE = 26;
const int LED_POOR = 27;
const int LED_HAZARDOUS = 14;
const int BUZZER_PIN = 32;

const int MQ2_PIN = 34;
const int MQ135_PIN = 35;

// Alert when category is Poor (2) or Hazardous (3). category_index >= ALERT_THRESHOLD
const int ALERT_THRESHOLD = 2;

// -------------------- Labels (4 categories: abstract-aligned) --------------------
// Model outputs 6 classes; we map to 4: Good, Moderate, Poor, Hazardous
const char* LABELS_4[] = { "Good", "Moderate", "Poor", "Hazardous" };

// -------------------- WiFi / MQTT --------------------
const char* ssid = "POCO";
const char* password = "password";

const char* mqtt_server = "broker.emqx.io";
const int mqtt_port = 1883;
const char* mqtt_client_id = "pollution_monitor_esp32";
const char* mqtt_topic_sensors = "pollution_monitor/sensors";
const char* mqtt_topic_prediction = "pollution_monitor/prediction";
const char* mqtt_topic_status = "pollution_monitor/status";
const char* mqtt_topic_log = "pollution_monitor/log";
const char* mqtt_topic_alert = "pollution_monitor/alert";

WiFiClient espClient;
PubSubClient client(espClient);

unsigned long lastMsg = 0;
const unsigned long publishInterval = 5000;

// -------------------- WiFi / MQTT Helpers --------------------
void setup_wifi() {
  delay(10);
  Serial.print("Connecting to ");
  Serial.println(ssid);

  WiFi.mode(WIFI_STA);
  WiFi.begin(ssid, password);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println("\nWiFi connected");
  Serial.print("IP address: ");
  Serial.println(WiFi.localIP());
}

void callback(char* topic, byte* payload, unsigned int length) {
  Serial.print("Message arrived [");
  Serial.print(topic);
  Serial.print("] ");
  for (int i = 0; i < length; i++) Serial.print((char)payload[i]);
  Serial.println();
}

void reconnect() {
  while (!client.connected()) {
    Serial.print("Attempting MQTT connection...");
    if (client.connect(mqtt_client_id)) {
      Serial.println("connected");
      client.publish(mqtt_topic_status, "online");
    } else {
      Serial.print("failed, rc=");
      Serial.print(client.state());
      Serial.println(" try again in 5 seconds");
      delay(5000);
    }
  }
}

// -------------------- Setup --------------------
void setup() {
  Serial.begin(115200);

  pinMode(LED_GOOD, OUTPUT);
  pinMode(LED_MODERATE, OUTPUT);
  pinMode(LED_POOR, OUTPUT);
  pinMode(LED_HAZARDOUS, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);

  setup_wifi();
  client.setServer(mqtt_server, mqtt_port);
  client.setCallback(callback);

  model = tflite::GetModel(model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema mismatch!");
    while (1);
  }

  // Use ALL ops so no missing-op crashes ever happen
  static tflite::AllOpsResolver resolver;

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize, nullptr);

  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors() failed");
    while (1) {
      delay(1000);  // Halt safely
    }
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  Serial.println("Model Loaded Successfully!");
  Serial.println("System ready!");
}

// Map model output (0-5) to 4 categories: 0=Good, 1=Moderate, 2=Poor, 3=Hazardous
static int best_idx_to_category_index(int best_idx) {
  if (best_idx <= 1) return 0;   // Good (was Good, Satisfactory)
  if (best_idx == 2) return 1;   // Moderate
  if (best_idx <= 4) return 2;   // Poor (was Poor, Very Poor)
  return 3;                      // Hazardous (was Severe)
}

// -------------------- Loop --------------------
void loop() {
  if (!client.connected()) reconnect();
  client.loop();

  // Read sensors
  int mq2_val = analogRead(MQ2_PIN);
  int mq135_val = analogRead(MQ135_PIN);

  // Normalize to 0–1
  float f1 = mq2_val / 4095.0f;
  float f2 = mq135_val / 4095.0f;

  // Shift sliding window
  for (int t = 0; t < 9; t++) {
    for (int f = 0; f < 12; f++) {
      window[t][f] = window[t + 1][f];
    }
  }

  // Insert newest sample
  window[9][0] = f1;   // MQ2
  window[9][1] = f2;   // MQ135
  for (int f = 2; f < 12; f++) window[9][f] = 0;

  // Quantize into model input
  float scale = input->params.scale;
  int zero_point = input->params.zero_point;

  for (int t = 0; t < 10; t++) {
    for (int f = 0; f < 12; f++) {
      int q = (int)(window[t][f] / scale) + zero_point;
      if (q > 127) q = 127;
      if (q < -128) q = -128;
      input->data.int8[t * 12 + f] = (int8_t)q;
    }
  }

  // Run inference
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("Invoke failed");
    return;
  }

  // Read output
  int best_idx = 0;
  int8_t max_score = -128;
  for (int i = 0; i < 6; ++i) {
    if (output->data.int8[i] > max_score) {
      max_score = output->data.int8[i];
      best_idx = i;
    }
  }

  // Map to 4 categories (Good, Moderate, Poor, Hazardous)
  int category_index = best_idx_to_category_index(best_idx);
  const char* category = LABELS_4[category_index];
  bool alert = (category_index >= ALERT_THRESHOLD);  // Poor or Hazardous

  Serial.print("MQ2: ");
  Serial.print(mq2_val);
  Serial.print(" MQ135: ");
  Serial.print(mq135_val);
  Serial.print(" -> ");
  Serial.print(category);
  if (alert) Serial.print(" [ALERT]");
  Serial.println();

  // LEDs (unchanged mapping: 0,1->Good; 2->Moderate; 3,4->Poor; 5->Hazardous)
  digitalWrite(LED_GOOD, LOW);
  digitalWrite(LED_MODERATE, LOW);
  digitalWrite(LED_POOR, LOW);
  digitalWrite(LED_HAZARDOUS, LOW);
  if (best_idx == 0 || best_idx == 1) digitalWrite(LED_GOOD, HIGH);
  else if (best_idx == 2) digitalWrite(LED_MODERATE, HIGH);
  else if (best_idx == 3 || best_idx == 4) digitalWrite(LED_POOR, HIGH);
  else digitalWrite(LED_HAZARDOUS, HIGH);

  // Buzzer: on when Poor or Hazardous (threshold exceeded)
  digitalWrite(BUZZER_PIN, alert ? HIGH : LOW);

  // MQTT publish
  unsigned long now = millis();
  if (now - lastMsg > publishInterval) {
    lastMsg = now;

    char sensorMsg[256];
    snprintf(sensorMsg, sizeof(sensorMsg),
             "{\"mq2\":%d,\"mq135\":%d}", mq2_val, mq135_val);
    client.publish(mqtt_topic_sensors, sensorMsg);

    // Prediction: 4 categories, index 0-3 (abstract-aligned)
    char predictionMsg[256];
    snprintf(predictionMsg, sizeof(predictionMsg),
             "{\"label\":\"%s\",\"index\":%d,\"raw_index\":%d,\"score\":%d}",
             category, category_index, best_idx, max_score);
    client.publish(mqtt_topic_prediction, predictionMsg);

    // Structured log for Node-RED history (one JSON object per message)
    char logMsg[320];
    snprintf(logMsg, sizeof(logMsg),
             "{\"uptime_ms\":%lu,\"mq2\":%d,\"mq135\":%d,\"category\":\"%s\","
             "\"category_index\":%d,\"raw_index\":%d,\"score\":%d,\"alert\":%s}",
             (unsigned long)now, mq2_val, mq135_val, category,
             category_index, best_idx, max_score, alert ? "true" : "false");
    client.publish(mqtt_topic_log, logMsg);

    // Alert topic: only when pollution exceeds threshold (Poor or Hazardous)
    if (alert) {
      client.publish(mqtt_topic_alert, logMsg);
    }

    Serial.println("Data published to MQTT");
  }

  delay(2000);
}