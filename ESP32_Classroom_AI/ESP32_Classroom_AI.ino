/*
  ESP32_Classroom_AI.ino
  ESP32-CAM (AI Thinker) + TensorFlow Lite Micro: phân loại mức độ đông của lớp học
  4 mức: trong / vang / dong / rat_dong.

  TensorFlowLite_ESP32, camera RGB565 96x96, tách task
  (AI ở loop, web + MQTT ở core 0), bộ lọc DHT22, LED GPIO 33, trang /status gỡ lỗi.

    - Pixel đưa vào 0..255, thứ tự lớp trong/vang/dong/rat_dong, tự nhận mô hình 1 hoặc 3 kênh
    - Chạy AI 2 lần/giây + bỏ phiếu 3 kết quả gần nhất (mức không nhấp nháy)
    - Chỉ loop() chạm camera; web lấy ảnh từ bản sao mới nhất (hết tranh frame buffer)
    - MQTT tách topic ASCII, có Last Will (offline tự báo), ID theo MAC
    - Tự khởi động lại nếu camera lỗi liên tục; in lý do reset (brownout/treo/...)
    - /status: thời gian publish, bộ nhớ trống, stack còn lại của từng task
    - WiFi nằm trong secrets.h 

  Tools: Board "AI Thinker ESP32-CAM".
  Cạnh file này cần có: secrets.h, classroom_model.h, classroom_model.cpp.
*/
#include <Arduino.h>
#include <WiFi.h>
#include <PubSubClient.h>
#include <WebServer.h>
#include "esp_camera.h"
#include "img_converters.h"
#include "esp_heap_caps.h"
#include "esp_system.h"
#include "DHT.h"

#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "secrets.h"           
#include "classroom_model.h"

const char* ssid     = WIFI_SSID;
const char* password = WIFI_PASS;

const char* mqtt_server = "broker.emqx.io";  
const int   mqtt_port   = 1883;
const char* TOPIC_STATUS = "uit_nhom10/classroom/status";
const char* TOPIC_TEMP   = "uit_nhom10/classroom/temperature";
const char* TOPIC_HUM    = "uit_nhom10/classroom/humidity";
const char* TOPIC_ONLINE = "uit_nhom10/classroom/online";   

#define DHTPIN  13
#define DHTTYPE DHT22

#define AI_INTERVAL_MS    500   
#define SMOOTH_N          3    
#define SEND_INTERVAL_MS  1000  
#define CAM_FAIL_RESTART  20    
#define CAM_VFLIP         0     
#define CAM_HMIRROR       0

DHT dht(DHTPIN, DHTTYPE);
WebServer server(80);

// Chân camera AI Thinker ESP32-CAM
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

#define IMG_W 96
#define IMG_H 96

tflite::AllOpsResolver resolver;
tflite::ErrorReporter* error_reporter = nullptr;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;

const int kTensorArenaSize = 110 * 1024;
uint8_t* tensor_arena = nullptr;
int g_channels = 3;                       

const char* classes[] = {"trong", "vang", "dong", "rat_dong"};
const int kNumClasses = 4;

volatile float lastTemp = NAN, lastHum = NAN;  
volatile float rawT = NAN, rawH = NAN;          
volatile int   g_state = -1;                    
volatile int   g_raw = -1;                      
volatile uint32_t g_invokeMs = 0;
volatile uint32_t g_camFail = 0;               

static uint8_t latestFrame[IMG_W * IMG_H * 2];
static bool frameValid = false;
SemaphoreHandle_t frameMutex = nullptr;

TaskHandle_t webTaskHandle = nullptr, mqttTaskHandle = nullptr;

WiFiClient espClient;
PubSubClient client(espClient);
uint32_t lastMqttTry = 0;
char mqttClientId[32];
volatile bool     mqttConnected = false;
volatile int      mqttState = -1;
volatile int      lastPubState = -1;          
volatile uint32_t lastPubMs = 0, lastPubGap = 0, pubOk = 0, pubFail = 0;
volatile uint32_t lastPubDur = 0, maxPubDur = 0;   

const char* resetReasonText() {
  switch (esp_reset_reason()) {
    case ESP_RST_POWERON:   return "bat nguon";
    case ESP_RST_SW:        return "ESP.restart()";
    case ESP_RST_PANIC:     return "LOI CHUONG TRINH (panic)";
    case ESP_RST_INT_WDT:   return "treo (watchdog ngat)";
    case ESP_RST_TASK_WDT:  return "treo (watchdog task)";
    case ESP_RST_WDT:       return "treo (watchdog)";
    case ESP_RST_BROWNOUT:  return "THIEU NGUON (brownout)";
    case ESP_RST_DEEPSLEEP: return "deep sleep";
    default:                return "khac";
  }
}

bool setup_wifi_mqtt() {
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(ssid, password);
  Serial.printf("Dang ket noi WiFi '%s'", ssid);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 20000) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();
  WiFi.setSleep(false);  
  client.setServer(mqtt_server, mqtt_port);
  client.setKeepAlive(60);
  client.setSocketTimeout(3);

  uint64_t mac = ESP.getEfuseMac();              
  snprintf(mqttClientId, sizeof(mqttClientId), "esp32cam-%04X%08X",
           (unsigned)(mac >> 32) & 0xFFFF, (unsigned)(mac & 0xFFFFFFFF));

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi that bai (chi ho tro 2.4GHz). Se thu lai sau.");
    return false;
  }
  Serial.print("WiFi OK, IP: ");
  Serial.println(WiFi.localIP());
  Serial.printf("  -> dat CAM_URL tren dashboard = http://%s/capture\n", WiFi.localIP().toString().c_str());
  return true;
}

bool ensureMqtt() {
  if (client.connected()) return true;
  if (WiFi.status() != WL_CONNECTED) return false;
  if (millis() - lastMqttTry < 5000) return false;
  lastMqttTry = millis();
  Serial.print("Dang ket noi MQTT... ");
  uint32_t t0 = millis();
  if (client.connect(mqttClientId, TOPIC_ONLINE, 1, true, "offline")) {
    client.publish(TOPIC_ONLINE, "online", true);
    Serial.printf("OK (%lu ms)\n", (unsigned long)(millis() - t0));
    return true;
  }
  Serial.printf("that bai, rc=%d (%lu ms)\n", client.state(), (unsigned long)(millis() - t0));
  return false;
}

// task rieng cho mqtt
void mqttTask(void* pv) {
  uint32_t lastStatus = 0, lastEnv = 0;
  char buf[16];
  for (;;) {
    if (ensureMqtt()) {
      client.loop();
      int st = g_state;
      if (st >= 0 && (st != lastPubState || millis() - lastStatus >= SEND_INTERVAL_MS)) {
        lastStatus = millis();
        uint32_t t0 = millis();
        bool ok = client.publish(TOPIC_STATUS, classes[st], true); 
        uint32_t dur = millis() - t0;
        uint32_t now = millis();
        lastPubGap = lastPubMs ? now - lastPubMs : 0;
        lastPubMs = now;
        lastPubDur = dur;
        if (dur > maxPubDur) maxPubDur = dur;
        lastPubState = st;
        if (ok) pubOk++; else pubFail++;
        Serial.printf("[MQTT] %s %s (publish %lu ms, cach lan truoc %lu ms)\n",
                      ok ? "OK" : "LOI", classes[st], (unsigned long)dur, (unsigned long)lastPubGap);
      }
      float t = lastTemp, h = lastHum;
      if (!isnan(t) && !isnan(h) && millis() - lastEnv >= 2000) {
        lastEnv = millis();
        snprintf(buf, sizeof(buf), "%.1f", t);
        client.publish(TOPIC_TEMP, buf, true);
        snprintf(buf, sizeof(buf), "%.1f", h);
        client.publish(TOPIC_HUM, buf, true);
      }
    }
    mqttConnected = client.connected();
    mqttState = client.state();
    vTaskDelay(20 / portTICK_PERIOD_MS);
  }
}

int rejectCount = 0;

void readDHT() {
  float h = dht.readHumidity();
  float t = dht.readTemperature();
  rawT = t; rawH = h;                                 
  if (isnan(h) || isnan(t) || t < -10 || t > 60 || h < 5 || h > 100) {
    Serial.println("DHT22: doc loi/ngoai khoang, giu gia tri cu");
    return;
  }
  float lt = lastTemp, lh = lastHum;
  bool bigJump = !isnan(lt) && (fabsf(t - lt) > 5.0f || fabsf(h - lh) > 20.0f);
  if (bigJump && rejectCount < 3) {
    rejectCount++;
    Serial.printf("DHT22: nhay lon, cho xac nhan (%d/3)\n", rejectCount);
    return;
  }
  rejectCount = 0;
  lastTemp = t;
  lastHum = h;
}

// ---- Camera ----
bool initCamera() {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM; config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM; config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM; config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM; config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM; config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM; config.pin_href = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM; config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM; config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_RGB565;
  config.frame_size = FRAMESIZE_96X96;
  config.jpeg_quality = 12;
  config.fb_count = 1;
  config.fb_location = psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed: 0x%x\n", err);
    return false;
  }
  sensor_t* s = esp_camera_sensor_get();
  if (s) {
    s->set_vflip(s, CAM_VFLIP);
    s->set_hmirror(s, CAM_HMIRROR);
  }
  for (int i = 0; i < 3; i++) {                      
    camera_fb_t* fb = esp_camera_fb_get();
    if (fb) esp_camera_fb_return(fb);
    delay(100);
  }
  Serial.println("Camera khoi tao thanh cong!");
  return true;
}

// TensorFlow Lite
bool initTensorFlow() {
  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;

  Serial.printf("Model len=%u, magic=%c%c%c%c\n", classroom_model_len,
                classroom_model[4], classroom_model[5], classroom_model[6], classroom_model[7]);

  model = tflite::GetModel(classroom_model);
  if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Loi: model khong hop le hoac sai schema!");
    return false;
  }

  tensor_arena = (uint8_t*)heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (tensor_arena) Serial.println("Arena: RAM trong");
  else {
    tensor_arena = (uint8_t*)heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    Serial.println("Arena: PSRAM");
  }
  if (tensor_arena == nullptr) {
    Serial.println("Loi: Khong cap phat duoc tensor arena trong PSRAM. Da bat PSRAM trong Tools chua?");
    return false;
  }

  interpreter = new tflite::MicroInterpreter(
    model, resolver, tensor_arena, kTensorArenaSize, error_reporter);
  if (interpreter == nullptr || interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("Loi: AllocateTensors that bai! Tang kTensorArenaSize.");
    return false;
  }

  TfLiteTensor* in = interpreter->input(0);
  if (in->dims->size != 4 || in->dims->data[1] != IMG_H || in->dims->data[2] != IMG_W ||
      (in->dims->data[3] != 1 && in->dims->data[3] != 3)) {
    Serial.print("Loi: input model khong dung dang 1x96x96x(1|3): ");
    for (int i = 0; i < in->dims->size; i++) Serial.printf("%d ", in->dims->data[i]);
    Serial.println();
    return false;
  }
  g_channels = in->dims->data[3];

  TfLiteTensor* out = interpreter->output(0);
  if (out->dims->data[out->dims->size - 1] != kNumClasses) {
    Serial.printf("Loi: model co %d dau ra, code can %d!\n", out->dims->data[out->dims->size - 1], kNumClasses);
    return false;
  }

  Serial.printf("Input type=%d, %d kenh | scale=%.4f zero_point=%d\n",
                in->type, g_channels, in->params.scale, in->params.zero_point);
  Serial.printf("Arena da dung: %u bytes (dang cap %d)\n",
                (unsigned)interpreter->arena_used_bytes(), kTensorArenaSize);
  Serial.println("TensorFlow Lite khoi tao thanh cong!");
  return true;
}

void handle_capture() {
  static uint8_t tmp[IMG_W * IMG_H * 2];              
  bool ok = false;
  if (xSemaphoreTake(frameMutex, pdMS_TO_TICKS(200)) == pdTRUE) {
    if (frameValid) { memcpy(tmp, latestFrame, sizeof(tmp)); ok = true; }
    xSemaphoreGive(frameMutex);
  }
  if (!ok) { server.send(503, "text/plain", "chua co anh"); return; }

  uint8_t* jpg = nullptr;
  size_t jpg_len = 0;
  if (!fmt2jpg(tmp, sizeof(tmp), IMG_W, IMG_H, PIXFORMAT_RGB565, 85, &jpg, &jpg_len)) {
    server.send(500, "text/plain", "ma hoa JPEG that bai");
    return;
  }
  server.sendHeader("Cache-Control", "no-store");
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.send_P(200, "image/jpeg", (const char*)jpg, jpg_len);
  free(jpg);
}

void handle_view() {
  server.send(200, "text/html",
    "<html><body style='margin:0;background:#000;text-align:center'>"
    "<img id=i style='width:min(92vmin,768px);image-rendering:pixelated'>"
    "<script>var i=document.getElementById('i');function n(){i.src='/capture?t='+Date.now()}"
    "i.onload=function(){setTimeout(n,500)};i.onerror=function(){setTimeout(n,1500)};n();</script>"
    "</body></html>");
}

void handle_status() {
  uint32_t now = millis();
  int s = g_state, r = g_raw, ps = lastPubState;
  String h = "<html><head><meta charset='utf-8'><meta http-equiv='refresh' content='2'>"
             "<style>body{font-family:monospace;font-size:18px;padding:16px}</style></head><body>";
  h += "<b>Uptime:</b> " + String(now / 1000) + " s (so nay ve 0 la ESP vua reset)<br>";
  h += "<b>Reset lan truoc do:</b> " + String(resetReasonText()) + "<br>";
  h += "<b>WiFi:</b> " + String(WiFi.status() == WL_CONNECTED ? "OK" : "MAT") +
       " (RSSI " + String(WiFi.RSSI()) + " dBm)<br>";
  h += "<b>MQTT:</b> " + String(mqttConnected ? "OK" : "MAT KET NOI") + " (rc=" + String(mqttState) + ")<br>";
  h += "<b>Broker:</b> " + String(mqtt_server) + " &nbsp; <b>ID:</b> " + String(mqttClientId) + "<br><br>";
  h += "<b>Muc (sau bo phieu):</b> " + String(s >= 0 ? classes[s] : "chua co") + "<br>";
  h += "<b>Muc tho:</b> " + String(r >= 0 ? classes[r] : "chua co") + "<br>";
  h += "<b>Gui gan nhat:</b> " + String(ps >= 0 ? classes[ps] : "chua gui") + ", " +
       String(lastPubMs ? (now - lastPubMs) / 1000.0 : -1.0, 1) + " s truoc<br>";
  h += "<b>Khoang cach 2 lan gui:</b> " + String(lastPubGap) + " ms<br>";
  h += "<b>publish() mat:</b> " + String(lastPubDur) + " ms (max " + String(maxPubDur) + " ms)<br>";
  h += "<b>Gui OK / LOI:</b> " + String(pubOk) + " / " + String(pubFail) + "<br><br>";
  h += "<b>Invoke:</b> " + String(g_invokeMs) + " ms &nbsp; <b>Kenh:</b> " + String(g_channels) +
       " &nbsp; <b>Loi camera lien tiep:</b> " + String(g_camFail) + "<br>";
  h += "<b>Heap trong:</b> " + String(ESP.getFreeHeap() / 1024) + " KB &nbsp; <b>PSRAM trong:</b> " +
       String(ESP.getFreePsram() / 1024) + " KB<br>";
  h += "<b>Stack con lai:</b> web " + String((unsigned)uxTaskGetStackHighWaterMark(webTaskHandle)) +
       " B, mqtt " + String((unsigned)uxTaskGetStackHighWaterMark(mqttTaskHandle)) +
       " B (gan 0 la sap tran)<br><br>";
  h += "<b>DHT22 tho:</b> t=" + String((float)rawT, 1) + " h=" + String((float)rawH, 1) + "<br>";
  h += "<b>DHT22 dang dung:</b> t=" + String((float)lastTemp, 1) + " h=" + String((float)lastHum, 1) + "<br>";
  h += "<br><a href='/view'>Xem anh mo hinh dang thay</a>";
  h += "</body></html>";
  server.send(200, "text/html", h);
}

void webTask(void* pv) {
  for (;;) {
    server.handleClient();
    vTaskDelay(5 / portTICK_PERIOD_MS);
  }
}

void dhtTask(void* pv) {
  for (;;) {
    readDHT();
    vTaskDelay(pdMS_TO_TICKS(2100));
  }
}
void camTask(void* pv);
void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.printf("\n=== ESP32-CAM lop hoc === reset lan truoc: %s\n", resetReasonText());
  dht.begin();
  pinMode(33, OUTPUT);
  digitalWrite(33, LOW);
  frameMutex = xSemaphoreCreateMutex();
  if (!initCamera() || !initTensorFlow()) {
    Serial.println("Khoi tao that bai! Restart sau 3 giay...");
    delay(3000);
    ESP.restart();
  }

  setup_wifi_mqtt();

  server.on("/", HTTP_GET, []() { server.send(200, "text/plain", "ESP32 OK - /capture /view /status"); });
  server.on("/capture", HTTP_GET, handle_capture);
  server.on("/view", HTTP_GET, handle_view);
  server.on("/status", HTTP_GET, handle_status);
  server.begin();
  Serial.println("HTTP server started");

  xTaskCreatePinnedToCore(webTask, "web", 16384, NULL, 1, &webTaskHandle, 0);
  xTaskCreatePinnedToCore(mqttTask, "mqtt", 8192, NULL, 1, &mqttTaskHandle, 0);
  xTaskCreatePinnedToCore(dhtTask, "dht", 4096, NULL, 2, NULL, 1);
  xTaskCreatePinnedToCore(camTask, "cam", 4096, NULL, 2, NULL, 1);
}

static inline void setInput(TfLiteTensor* input, int idx, float v) {
  if (input->type == kTfLiteFloat32) {
    input->data.f[idx] = v;
  } else if (input->type == kTfLiteInt8) {
    int q = (int)roundf(v / input->params.scale) + input->params.zero_point;
    if (q < -128) q = -128;
    if (q > 127) q = 127;
    input->data.int8[idx] = (int8_t)q;
  } else if (input->type == kTfLiteUInt8) {
    int q = (int)roundf(v / input->params.scale) + input->params.zero_point;
    if (q < 0) q = 0;
    if (q > 255) q = 255;
    input->data.uint8[idx] = (uint8_t)q;
  }
}

static inline float getOutput(TfLiteTensor* output, int i) {
  if (output->type == kTfLiteFloat32) return output->data.f[i];
  if (output->type == kTfLiteInt8)
    return (output->data.int8[i] - output->params.zero_point) * output->params.scale;
  if (output->type == kTfLiteUInt8)
    return (output->data.uint8[i] - output->params.zero_point) * output->params.scale;
  return 0;
}

// bo phieu
static int history[SMOOTH_N];
static int histCount = 0, histPos = 0;
int smooth(int v) {
  history[histPos] = v;
  histPos = (histPos + 1) % SMOOTH_N;
  if (histCount < SMOOTH_N) histCount++;
  int votes[kNumClasses] = {0};
  for (int i = 0; i < histCount; i++) votes[history[i]]++;
  int best = v;                                        // hòa phiếu thì ưu tiên kết quả mới nhất
  for (int k = 0; k < kNumClasses; k++)
    if (votes[k] > votes[best]) best = k;
  return best;
}

void camFailed(const char* why) {
  g_camFail = g_camFail + 1;
  Serial.printf("Loi camera (%s): %u/%d lan lien tiep\n", why, (unsigned)g_camFail, CAM_FAIL_RESTART);
  if (g_camFail >= CAM_FAIL_RESTART) {
    Serial.println("Camera loi qua nhieu lan, khoi dong lai...");
    delay(500);
    ESP.restart();
  }
  delay(200);
}

void camTask(void* pv) {
  for (;;) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (fb == nullptr) {
      camFailed("khong lay duoc frame");
    } else if (fb->format != PIXFORMAT_RGB565 || fb->width != IMG_W || fb->height != IMG_H) {
      esp_camera_fb_return(fb);
      camFailed("frame sai dinh dang/kich thuoc");
    } else {
      g_camFail = 0;
      if (xSemaphoreTake(frameMutex, pdMS_TO_TICKS(50)) == pdTRUE) {
        memcpy(latestFrame, fb->buf, sizeof(latestFrame));
        frameValid = true;
        xSemaphoreGive(frameMutex);
      }
      esp_camera_fb_return(fb);
    }
    vTaskDelay(pdMS_TO_TICKS(200));
  }
}

void loop() {
  static uint32_t lastWifiTry = 0;
  if (WiFi.status() != WL_CONNECTED && millis() - lastWifiTry > 10000) {
    lastWifiTry = millis();
    WiFi.disconnect();
    WiFi.begin(ssid, password);
  }
  digitalWrite(33, (WiFi.status() == WL_CONNECTED && mqttConnected) ? LOW : HIGH);

  static uint32_t lastAI = 0;
  if (millis() - lastAI < AI_INTERVAL_MS) { delay(5); return; }
  lastAI = millis();

  static uint8_t* aiFrame = (uint8_t*)ps_malloc(IMG_W * IMG_H * 2);
  bool ok = false;
  if (aiFrame && xSemaphoreTake(frameMutex, pdMS_TO_TICKS(100)) == pdTRUE) {
    if (frameValid) { memcpy(aiFrame, latestFrame, IMG_W * IMG_H * 2); ok = true; }
    xSemaphoreGive(frameMutex);
  }
  if (!ok) return;

  TfLiteTensor* input = interpreter->input(0);
  const uint16_t* pixels = (const uint16_t*)aiFrame;
  int index = 0;
  for (int i = 0; i < IMG_W * IMG_H; i++) {
    uint16_t p = pixels[i];
    p = (p >> 8) | (p << 8);
    float R = ((p >> 11) & 0x1F) * 255.0f / 31.0f;
    float G = ((p >> 5) & 0x3F) * 255.0f / 63.0f;
    float B = (p & 0x1F) * 255.0f / 31.0f;
    if (g_channels == 3) {
      setInput(input, index++, R);
      setInput(input, index++, G);
      setInput(input, index++, B);
    } else {
      setInput(input, index++, 0.299f * R + 0.587f * G + 0.114f * B);
    }
  }

  uint32_t t0 = millis();
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("Loi: Invoke that bai");
    delay(200);
    return;
  }
  g_invokeMs = millis() - t0;

  TfLiteTensor* output = interpreter->output(0);
  int max_idx = 0;
  for (int i = 1; i < kNumClasses; i++) {
    if (getOutput(output, i) > getOutput(output, max_idx)) max_idx = i;
  }
  g_raw = max_idx;
  g_state = smooth(max_idx);

  Serial.printf("Invoke %ums | T=%.1fC H=%.1f%% | tho=%s -> muc=%s |", (unsigned)g_invokeMs,
                (float)lastTemp, (float)lastHum, classes[max_idx], classes[g_state]);
  for (int i = 0; i < kNumClasses; i++) Serial.printf(" %s=%.2f", classes[i], getOutput(output, i));
  Serial.println();
}