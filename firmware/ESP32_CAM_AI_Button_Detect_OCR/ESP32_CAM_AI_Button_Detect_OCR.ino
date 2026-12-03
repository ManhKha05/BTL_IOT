
#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include "esp_camera.h"

#include "AudioFileSourceHTTPStream.h"
#include "AudioFileSourceBuffer.h"
#include "AudioGeneratorMP3.h"
#include "AudioOutputI2S.h"

// ==========================================
// 1. CONFIG
// ==========================================
// Wi-Fi credentials, server URL and API key live in secrets.h (not committed).
// Copy secrets.example.h -> secrets.h and fill in your own values.
#include "secrets.h"
 
// MAX98357A - Wiring da test
#define I2S_BCLK 4
#define I2S_LRC  2
#define I2S_DOUT 12

// ==========================================
// 1B. OBSTACLE SENSOR + PASSIVE BUZZER
// ==========================================
// HY-SRF05 ECHO must use a 5V -> 3.3V voltage divider.
#define TRIG_PIN          13
#define ECHO_PIN          14
#define BUZZER_PIN        15
#define BUZZER_LEDC_CH    6  // Core 3.x: dedicated LEDC channel, not camera XCLK channel 0.

#define SCAN_PERIOD_MS    60
#define ECHO_TIMEOUT_US   25000UL
#define MAX_DIST_CM       200
#define BUZZER_FREQ       2700
#define BEEP_MS           60

#define ALERT_FAR_CM      150
#define ALERT_MID_CM      100
#define ALERT_NEAR_CM     50
#define STILL_MUTE_MS     3000
#define STILL_DELTA_CM    8

volatile int g_distanceCm = -1;
static bool s_buzzerOn = false; // accessed only by buzzerTask
static bool sensorTasksReady = false;

static int readDistanceCm() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  unsigned long us = pulseIn(ECHO_PIN, HIGH, ECHO_TIMEOUT_US);
  if (us == 0) return -1;
  int cm = (int)(us / 58);
  if (cm < 2 || cm > MAX_DIST_CM) return -1;
  return cm;
}

static int median3(int a, int b, int c) {
  if (a > b) { int t = a; a = b; b = t; }
  if (b > c) { int t = b; b = c; c = t; }
  if (a > b) { int t = a; a = b; b = t; }
  return b;
}

void sensorTask(void*) {
  int h[3] = {999, 999, 999};
  uint8_t i = 0;
  TickType_t last = xTaskGetTickCount();
  for (;;) {
    int d = readDistanceCm();
    h[i] = (d < 0) ? 999 : d;
    i = (i + 1) % 3;
    int m = median3(h[0], h[1], h[2]);
    g_distanceCm = (m > MAX_DIST_CM) ? -1 : m;
    vTaskDelayUntil(&last, pdMS_TO_TICKS(SCAN_PERIOD_MS));
  }
}

static void buzzer(bool on) {
  if (on == s_buzzerOn) return;
  s_buzzerOn = on;
  ledcWriteTone(BUZZER_PIN, on ? BUZZER_FREQ : 0);
}

static int gapFor(int d) {
  if (d < 0 || d >= ALERT_FAR_CM) return -1;
  if (d < ALERT_NEAR_CM) return 0;
  if (d < ALERT_MID_CM) return 120;
  return 400;
}

static int effectiveGap() {
  static int refD = -1;
  static uint32_t refT = 0;
  int d = g_distanceCm;
  uint32_t now = millis();

  if (d < 0) { refD = -1; return -1; }
  if (refD < 0 || abs(d - refD) >= STILL_DELTA_CM) {
    refD = d;
    refT = now;
  }
  int gap = gapFor(d);
  // Preserve original behavior: continuous alarm (<50cm) never auto-mutes.
  if (STILL_MUTE_MS > 0 && gap > 0 && now - refT > STILL_MUTE_MS) return -1;
  return gap;
}

void buzzerTask(void*) {
  for (;;) {
    int gap = effectiveGap();
    if (gap < 0) {
      buzzer(false);
      vTaskDelay(pdMS_TO_TICKS(20));
      continue;
    }
    buzzer(true);
    if (gap == 0) {
      vTaskDelay(pdMS_TO_TICKS(20));
      continue;
    }
    vTaskDelay(pdMS_TO_TICKS(BEEP_MS));
    buzzer(false);
    for (int t = 0; t < gap; t += 20) {
      int g = effectiveGap();
      if (g >= 0 && g < gap) break;
      vTaskDelay(pdMS_TO_TICKS(20));
    }
  }
}

static bool initObstacleWarning() {
  pinMode(TRIG_PIN, OUTPUT);
  digitalWrite(TRIG_PIN, LOW);
  pinMode(ECHO_PIN, INPUT);

  // Core 3.x: channel 6 uses a different LEDC timer from camera channel 0.
  if (!ledcAttachChannel(BUZZER_PIN, BUZZER_FREQ, 8, BUZZER_LEDC_CH)) {
    Serial.println("[SENSOR] Cannot attach buzzer LEDC channel");
    return false;
  }
  ledcWriteTone(BUZZER_PIN, 0);

  BaseType_t sensorOK = xTaskCreatePinnedToCore(
      sensorTask, "sensor", 4096, nullptr, 3, nullptr, 1);
  BaseType_t buzzerOK = xTaskCreatePinnedToCore(
      buzzerTask, "buzzer", 4096, nullptr, 2, nullptr, 1);

  sensorTasksReady = (sensorOK == pdPASS && buzzerOK == pdPASS);
  Serial.println(sensorTasksReady ? "[SENSOR] Warning tasks started"
                                  : "[SENSOR] ERROR: FreeRTOS task allocation failed");
  return sensorTasksReady;
}

// ==========================================
// 2. AI THINKER ESP32-CAM CAMERA PINS
// ==========================================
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

// ==========================================
// 3. GLOBAL
// ==========================================
WebServer webServer(80);
bool busy = false;
bool cameraReady = false;

AudioGeneratorMP3* mp3 = nullptr;
AudioFileSourceHTTPStream* audioFile = nullptr;
AudioFileSourceBuffer* audioBuffer = nullptr;
AudioOutputI2S* audioOut = nullptr;

// ==========================================
// 4. CAMERA INITIALIZATION
// ==========================================
bool initCamera() {
  camera_config_t config = {};

  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;

  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;

  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;

  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;

  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;

  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  if (psramFound()) {
    config.frame_size = FRAMESIZE_UXGA;
    config.jpeg_quality = 10; // Giong ban test do net
    config.fb_count = 1;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
  } else {
    config.frame_size = FRAMESIZE_SVGA;
    config.jpeg_quality = 12;
    config.fb_count = 1;
    config.fb_location = CAMERA_FB_IN_DRAM;
    config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
  }

  esp_err_t err = esp_camera_init(&config);

  if (err != ESP_OK) {
    Serial.printf(
      "[CAMERA] Init failed: 0x%x\n", err
    );
    return false;
  }

  // Chinh huong anh tai SENSOR, truoc khi ma hoa JPEG.
  // Ket hop vertical flip + horizontal mirror = xoay 180 do.
  // Luu y: khong doi trai/phai theo he toa do cua camera sau khi da xoay.
  sensor_t* sensor = esp_camera_sensor_get();
  if (sensor == nullptr) {
    Serial.println("[CAMERA] Sensor unavailable");
    esp_camera_deinit();
    return false;
  }

  int flipOK = sensor->set_vflip(sensor, 1);
  int mirrorOK = sensor->set_hmirror(sensor, 1);
  if (flipOK != 0 || mirrorOK != 0) {
    Serial.printf("[CAMERA] Orientation error: v=%d h=%d\n", flipOK, mirrorOK);
    esp_camera_deinit();
    return false;
  }

  // Giu profile xu ly anh cua ban test: OV2640 de mac dinh.
  // Neu module la OV3660, giu phan chinh mau cua ban test.
  if (sensor->id.PID == OV3660_PID) {
    sensor->set_brightness(sensor, 1);
    sensor->set_saturation(sensor, -2);
  }

  Serial.printf("[CAMERA] Ready! %s, JPEG quality=%d, rotate=180\n",
                psramFound() ? "1600x1200" : "800x600",
                psramFound() ? 10 : 12);
  return true;
}

// ==========================================
// 5. WIFI
// ==========================================
bool connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  Serial.print("[WIFI] Connecting");

  unsigned long start = millis();

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");

    if (millis() - start > 20000) {
      Serial.println("\n[WIFI] Timeout");
      return false;
    }
  }

  Serial.println();
  Serial.print("[WIFI] ESP32 IP: ");
  Serial.println(WiFi.localIP());

  return true;
}

// ==========================================
// 6. AUDIO CLEANUP
// ==========================================
void cleanupAudio() {
  if (mp3 != nullptr) {
    if (mp3->isRunning()) {
      mp3->stop();
    }
    delete mp3;
    mp3 = nullptr;
  }

  if (audioOut != nullptr) {
    delete audioOut;
    audioOut = nullptr;
  }

  if (audioBuffer != nullptr) {
    delete audioBuffer;
    audioBuffer = nullptr;
  }

  if (audioFile != nullptr) {
    audioFile->close();
    delete audioFile;
    audioFile = nullptr;
  }
}

// ==========================================
// 7. PLAY MP3 VIA MAX98357A
// ==========================================
bool playMP3(const String& url) {
  Serial.println("[AUDIO] URL: " + url);

  cleanupAudio();

  audioFile = new AudioFileSourceHTTPStream(
    url.c_str()
  );

  if (!audioFile || !audioFile->isOpen()) {
    Serial.println("[AUDIO] Cannot open MP3");
    cleanupAudio();
    return false;
  }

  audioBuffer = new AudioFileSourceBuffer(
    audioFile, 16384
  );

  audioOut = new AudioOutputI2S();

  if (!audioBuffer || !audioOut) {
    cleanupAudio();
    return false;
  }

  if (!audioOut->SetPinout(
        I2S_BCLK,
        I2S_LRC,
        I2S_DOUT
      )) {
    Serial.println("[AUDIO] I2S pin error");
    cleanupAudio();
    return false;
  }

  audioOut->SetGain(0.80);

  mp3 = new AudioGeneratorMP3();

  if (!mp3 || !mp3->begin(
        audioBuffer, audioOut
      )) {
    Serial.println("[AUDIO] MP3 start failed");
    cleanupAudio();
    return false;
  }

  Serial.println("[AUDIO] Playing...");

  unsigned long start = millis();
  bool timedOut = false;

  while (mp3->isRunning()) {
    if (!mp3->loop()) {
      mp3->stop();
      break;
    }

    // Safety timeout: 60 seconds
    if (millis() - start > 60000) {
      Serial.println("[AUDIO] Timeout");
      timedOut = true;
      mp3->stop();
      break;
    }

    delay(1);
  }

  cleanupAudio();

  Serial.println(timedOut ? "[AUDIO] Timeout/failed" : "[AUDIO] Decoder stopped");
  return !timedOut; // Decoder stopping does not guarantee audible output.
}

// ==========================================
// 8. CAPTURE -> POST -> JSON -> AUDIO
// ==========================================
bool captureAndProcess(
  const String& endpoint,
  String& description
) {
  if (!cameraReady) {
    description = "Camera not ready";
    return false;
  }

  if (WiFi.status() != WL_CONNECTED) {
    description = "WiFi disconnected";
    return false;
  }

  Serial.println("[CAMERA] Capturing...");

  // Cho auto-exposure/white-balance on dinh sau khi camera duoc khoi tao.
  // Hai frame dau duoc bo qua, khong anh huong jpeg goc gui di.
  for (int i = 0; i < 2; ++i) {
    camera_fb_t* warmup = esp_camera_fb_get();
    if (warmup != nullptr) esp_camera_fb_return(warmup);
    delay(120);
  }

  camera_fb_t* fb = esp_camera_fb_get();

  if (fb == nullptr) {
    description = "Camera capture failed";
    return false;
  }

  Serial.printf("[CAMERA] JPEG: %ux%u, %u bytes\n",
                (unsigned)fb->width, (unsigned)fb->height,
                (unsigned)fb->len);

  String url = String(SERVER_BASE) + endpoint;

  HTTPClient http;
  http.setTimeout(30000);

  if (!http.begin(url)) {
    esp_camera_fb_return(fb);
    description = "HTTP init failed";
    return false;
  }

  http.addHeader(
    "Content-Type",
    "image/jpeg"
  );

  if (strlen(API_KEY) > 0) {
    http.addHeader(
      "X-API-Key",
      API_KEY
    );
  }

  Serial.println("[HTTP] POST " + url);

  // Gui raw binary JPEG, khong multipart
  int statusCode = http.POST(
    fb->buf,
    fb->len
  );

  // Tra buffer anh ve camera driver
  esp_camera_fb_return(fb);

  Serial.printf(
    "[HTTP] Status: %d\n",
    statusCode
  );

  if (statusCode != 200) {
    description = "HTTP error " +
                  String(statusCode);

    Serial.println(http.getString());
    http.end();
    return false;
  }

  // Doc JSON tu server
  String response = http.getString();
  http.end();

  JsonDocument doc;

  DeserializationError error =
      deserializeJson(doc, response);

  if (error) {
    Serial.println("[JSON] Parse failed");
    description = "Invalid JSON";
    return false;
  }

  bool success = doc["success"] | false;
  String audioUrl =
      doc["audio_url"].as<String>();

  description =
      doc["description"].as<String>();

  Serial.println(
    "[AI] Description: " + description
  );

  if (!success) {
    Serial.println("[AI] Processing failed");
    return false;
  }

  if (audioUrl.isEmpty()) {
    Serial.println("[AI] No audio_url");
    return false;
  }

  // Tao full URL
  String fullAudioUrl;

  if (audioUrl.startsWith("http://") ||
      audioUrl.startsWith("https://")) {
    fullAudioUrl = audioUrl;
  } else {
    if (!audioUrl.startsWith("/")) {
      audioUrl = "/" + audioUrl;
    }

    fullAudioUrl =
        String(SERVER_BASE) + audioUrl;
  }

  // Camera & audio share DMA/interrupt resources on classic ESP32.
  // Release camera only after returning fb and reading server response.
  Serial.println("[CAMERA] Deinitializing before audio...");
  esp_err_t deinitErr = esp_camera_deinit();
  if (deinitErr != ESP_OK) {
    Serial.printf("[CAMERA] Deinit failed: 0x%x\n", deinitErr);
    cameraReady = false;
    description = "Camera deinit failed";
    return false;
  }
  cameraReady = false;
  delay(100);

  bool audioOK = playMP3(fullAudioUrl);

  // Restore camera for the next Web request.
  Serial.println("[CAMERA] Reinitializing after audio...");
  cameraReady = initCamera();
  if (!cameraReady) {
    description = "Camera reinitialization failed";
    return false;
  }

  return audioOK;
}

// ==========================================
// 8B. PHYSICAL BUTTON (GPIO3 / UART0 RX)
// ==========================================
// AI Thinker ESP32-CAM: GPIO16 is tied to PSRAM, DO NOT use it.
// GPIO3 can be used as input if USB-UART TX is DISCONNECTED from GPIO3.
// Button wiring: GPIO3 -> momentary button -> GND.
// GPIO1 / UART TX remains available for Serial Monitor output.
#define BUTTON_PIN          3
#define BUTTON_HOLD_MS      1500UL
#define BUTTON_DEBOUNCE_MS  40UL

static bool buttonRaw = HIGH;
static bool buttonStable = HIGH;
static uint32_t buttonRawChangedAt = 0;
static uint32_t buttonPressedAt = 0;
static bool buttonLongHandled = false;

void runButtonAI(const char* mode, const char* endpoint) {
  if (busy) {
    Serial.println("[BUTTON] AI busy; ignored");
    return;
  }

  busy = true;
  Serial.printf("[BUTTON] Mode: %s\n", mode);
  String description;
  bool ok = captureAndProcess(String(endpoint), description);
  Serial.printf("[BUTTON] %s: %s\n", ok ? "DONE" : "FAILED", description.c_str());
  busy = false;
}

void handlePhysicalButton() {
  const uint32_t now = millis();
  const bool raw = digitalRead(BUTTON_PIN);

  if (raw != buttonRaw) {
    buttonRaw = raw;
    buttonRawChangedAt = now;
  }

  // Accept a changed state only once it stays steady for 40 ms.
  if ((uint32_t)(now - buttonRawChangedAt) >= BUTTON_DEBOUNCE_MS &&
      buttonStable != buttonRaw) {
    buttonStable = buttonRaw;

    if (buttonStable == LOW) {
      buttonPressedAt = now;
      buttonLongHandled = false;
      Serial.println("[BUTTON] Pressed");
    } else {
      // Short press starts on RELEASE, not immediately on press.
      if (!buttonLongHandled) {
        Serial.println("[BUTTON] Short press -> object detection");
        runButtonAI("detect", "/api/process/detect");
      } else {
        Serial.println("[BUTTON] Released after long press");
      }
    }
  }

  // Long press starts as soon as 1.5 s is reached, exactly once.
  if (buttonStable == LOW && !buttonLongHandled &&
      (uint32_t)(now - buttonPressedAt) >= BUTTON_HOLD_MS) {
    buttonLongHandled = true;
    Serial.println("[BUTTON] Long press -> OCR");
    runButtonAI("ocr", "/api/process/ocr");
  }
}

// ==========================================
// 9. WEB INTERFACE
// ==========================================
const char WEB_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport"
        content="width=device-width, initial-scale=1">
  <title>ESP32-CAM AI</title>
  <style>
    body {
      font-family: Arial, sans-serif;
      background: #f3f5f9;
      text-align: center;
      padding: 35px 15px;
    }

    .card {
      background: white;
      max-width: 420px;
      margin: auto;
      padding: 25px;
      border-radius: 16px;
      box-shadow: 0 4px 15px #0002;
    }

    button {
      width: 100%;
      padding: 16px;
      margin: 10px 0;
      border: none;
      border-radius: 10px;
      font-size: 17px;
      color: white;
      cursor: pointer;
    }

    button:disabled {
      opacity: .5;
      cursor: wait;
    }

    .detect { background: #2376db; }
    .ocr { background: #198754; }

    #status {
      margin-top: 20px;
      line-height: 1.6;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
    }
  </style>
</head>
<body>
  <div class="card">
    <h2>ESP32-CAM AI</h2>
    <p>Điều khiển chụp ảnh qua Web</p>

    <button class="detect"
            onclick="runAI('detect')">
      Chụp ảnh - Nhận diện vật thể
    </button>

    <button class="ocr"
            onclick="runAI('ocr')">
      Chụp ảnh - Đọc biển hiệu
    </button>

    <div id="status">Sẵn sàng</div>
  </div>

  <script>
    async function runAI(type) {
      const status =
          document.getElementById('status');

      const buttons =
          document.querySelectorAll('button');

      buttons.forEach(b => b.disabled = true);
      status.textContent =
          'Đang chụp, xử lý và phát âm thanh...';

      try {
        const response = await fetch(
          '/run?mode=' + type,
          { method: 'POST' }
        );

        const data = await response.json();

        if (!response.ok || !data.success) {
          throw new Error(
            data.description || 'Unknown error'
          );
        }

        status.textContent =
          'Hoàn thành!\n' + data.description;

      } catch (error) {
        status.textContent =
          'Lỗi: ' + error.message;
      } finally {
        buttons.forEach(b => b.disabled = false);
      }
    }
  </script>
</body>
</html>
)rawliteral";

void handleRoot() {
  webServer.send_P(
    200,
    "text/html; charset=utf-8",
    WEB_HTML
  );
}

void handleRun() {
  if (busy) {
    webServer.send(
      409,
      "application/json",
      "{\"success\":false,\"description\":\"Busy\"}"
    );
    return;
  }

  String mode = webServer.arg("mode");
  String endpoint;

  if (mode == "detect") {
    endpoint = "/api/process/detect";
  } else if (mode == "ocr") {
    endpoint = "/api/process/ocr";
  } else {
    webServer.send(
      400,
      "application/json",
      "{\"success\":false,\"description\":\"Invalid mode\"}"
    );
    return;
  }

  busy = true;

  String description;
  bool success = captureAndProcess(
    endpoint, description
  );

  busy = false;

  JsonDocument result;
  result["success"] = success;
  result["description"] = description;

  String json;
  serializeJson(result, json);

  webServer.send(
    success ? 200 : 500,
    "application/json",
    json
  );
}

// ==========================================
// 10. SETUP
// ==========================================
void setup() {
  Serial.begin(115200);
  delay(1500);

  Serial.println();
  Serial.println("ESP32-CAM AI Voice Starting...");

  Serial.printf(
    "[MEM] PSRAM: %u bytes\n",
    (unsigned int)ESP.getPsramSize()
  );

  pinMode(BUTTON_PIN, INPUT_PULLUP);
  Serial.println("[BUTTON] GPIO16 ready (short=detect, hold 1.5s=OCR)");

  initObstacleWarning();  // Tasks continue even if camera or Wi-Fi fails.

  cameraReady = initCamera();

  if (!cameraReady) {
    Serial.println("[ERROR] Camera failed");
    return;
  }

  if (!connectWiFi()) {
    Serial.println("[ERROR] WiFi failed. Sensor warnings remain active.");
  }

  webServer.on(
    "/",
    HTTP_GET,
    handleRoot
  );

  webServer.on(
    "/run",
    HTTP_POST,
    handleRun
  );

  webServer.begin();

  Serial.println("[WEB] Server started");
  Serial.print("[WEB] Open: http://");
  Serial.println(WiFi.localIP());
}

// ==========================================
// 11. LOOP
// ==========================================
void loop() {
  handlePhysicalButton();
  webServer.handleClient();
  static uint32_t lastSensorLog = 0;
  if (millis() - lastSensorLog >= 1000) {
    lastSensorLog = millis();
    Serial.printf("[SENSOR] Distance: %d cm\n", g_distanceCm);
  }
  delay(2);
}
