// hw_probe.h — instrument đo đạc phần cứng cho ESP32-CAM (Arduino Core 3.x)
//
// Header độc lập, KHÔNG thay đổi hành vi firmware khi PROBE_ENABLE = 0
// (mọi macro rỗng). Áp vào firmware bằng hw_probe.patch hoặc chèn tay các
// hook như mô tả trong docs/measurement/e2e_latency.md.
//
// Định dạng log (một dòng / sự kiện, qua Serial TX = GPIO1, 115200 baud):
//   @P,<req_id>,<stage>,<t_us>[,key=value...]
//   @HB,<t_us>,<distance_cm>,<free_heap>            (heartbeat cho thử xả pin)
//   @W,<t_us>,<event>,<distance_cm>                 (sự kiện cảnh báo, tùy chọn)
// t_us = esp_timer_get_time() (int64, micro giây kể từ boot, không tràn như micros()).
//
// Các cờ biên dịch (đặt trước #include "hw_probe.h" hoặc qua build flags):
//   PROBE_ENABLE            1 = bật instrument (mặc định 0)
//   PROBE_MARKER_PIN        GPIO đánh dấu cho logic analyzer (-1 = tắt, gợi ý 33)
//   PROBE_DISABLE_WIFI      1 = không kết nối Wi-Fi (chế độ đo dòng "chỉ sensing")
//   PROBE_DISABLE_SENSOR    1 = không chạy task siêu âm/buzzer (đo dòng Wi-Fi idle)
//   PROBE_AUTO_QUERY_S      >0 = tự kích hoạt truy vấn mỗi N giây (lặp đo E2E / xả pin)
//   PROBE_AUTO_MODE         "detect" hoặc "ocr" cho truy vấn tự động
//   PROBE_HEARTBEAT_S       chu kỳ in @HB (mặc định 10 s, 0 = tắt)
#pragma once

#include <Arduino.h>
#include "esp_timer.h"
#include "esp_random.h"

#ifndef PROBE_ENABLE
#define PROBE_ENABLE 0
#endif
#ifndef PROBE_MARKER_PIN
#define PROBE_MARKER_PIN -1
#endif
#ifndef PROBE_DISABLE_WIFI
#define PROBE_DISABLE_WIFI 0
#endif
#ifndef PROBE_DISABLE_SENSOR
#define PROBE_DISABLE_SENSOR 0
#endif
#ifndef PROBE_AUTO_QUERY_S
#define PROBE_AUTO_QUERY_S 0
#endif
#ifndef PROBE_AUTO_MODE
#define PROBE_AUTO_MODE "detect"
#endif
#ifndef PROBE_HEARTBEAT_S
#define PROBE_HEARTBEAT_S 10
#endif

#if PROBE_ENABLE

namespace hwprobe {

// req_id = <boot_id 8 hex>-<counter 4 số>, gửi lên server qua header X-Req-Id.
inline char* reqId() {
  static char buf[16] = "none";
  return buf;
}

inline uint32_t bootId() {
  static uint32_t id = 0;
  if (id == 0) id = esp_random() | 1u;
  return id;
}

inline void newRequest() {
  static uint16_t counter = 0;
  counter++;
  snprintf(reqId(), 16, "%08lx-%04u", (unsigned long)bootId(), (unsigned)counter);
}

// Một mutex nhỏ để các task (sensor/buzzer/loop) không in xen dòng.
inline SemaphoreHandle_t lock() {
  static SemaphoreHandle_t m = nullptr;
  if (m == nullptr) m = xSemaphoreCreateMutex();
  return m;
}

inline void emit(const char* line) {
  SemaphoreHandle_t m = lock();
  if (m) xSemaphoreTake(m, portMAX_DELAY);
  Serial.println(line);
  if (m) xSemaphoreGive(m);
}

inline void stage(const char* name, const char* extra = nullptr) {
  char line[128];
  int64_t t = esp_timer_get_time();
  if (extra && extra[0]) {
    snprintf(line, sizeof(line), "@P,%s,%s,%lld,%s", reqId(), name, (long long)t, extra);
  } else {
    snprintf(line, sizeof(line), "@P,%s,%s,%lld", reqId(), name, (long long)t);
  }
  emit(line);
}

inline void stageKV(const char* name, const char* key, long value) {
  char extra[48];
  snprintf(extra, sizeof(extra), "%s=%ld", key, value);
  stage(name, extra);
}

inline void markerInit() {
#if PROBE_MARKER_PIN >= 0
  pinMode(PROBE_MARKER_PIN, OUTPUT);
  digitalWrite(PROBE_MARKER_PIN, LOW);
#endif
}

inline void marker(bool level) {
#if PROBE_MARKER_PIN >= 0
  digitalWrite(PROBE_MARKER_PIN, level ? HIGH : LOW);
#else
  (void)level;
#endif
}

// Gọi trong sensorTask sau khi cập nhật g_distanceCm: đặt marker = 1 khi khoảng
// cách đã lọc (median3) rơi vào vùng cảnh báo (< far_cm), = 0 khi ra khỏi vùng.
// Trên logic analyzer: cạnh lên marker = thời điểm firmware "quyết định" có vật.
inline void warnDecision(int distanceCm, int farCm) {
  static bool inZone = false;
  bool now = (distanceCm >= 0 && distanceCm < farCm);
  if (now != inZone) {
    inZone = now;
    marker(now);
    char line[64];
    snprintf(line, sizeof(line), "@W,%lld,%s,%d", (long long)esp_timer_get_time(),
             now ? "enter" : "leave", distanceCm);
    emit(line);
  }
}

inline void heartbeat(int distanceCm) {
#if PROBE_HEARTBEAT_S > 0
  static int64_t last = 0;
  int64_t t = esp_timer_get_time();
  if (t - last >= (int64_t)PROBE_HEARTBEAT_S * 1000000LL) {
    last = t;
    char line[80];
    snprintf(line, sizeof(line), "@HB,%lld,%d,%u", (long long)t, distanceCm,
             (unsigned)ESP.getFreeHeap());
    emit(line);
  }
#else
  (void)distanceCm;
#endif
}

// true khi đến lúc chạy truy vấn tự động (chỉ dùng khi PROBE_AUTO_QUERY_S > 0).
inline bool autoQueryDue() {
#if PROBE_AUTO_QUERY_S > 0
  static int64_t next = 0;
  int64_t t = esp_timer_get_time();
  if (next == 0) next = t + 15000000LL;  // chờ 15 s sau boot cho Wi-Fi/camera ổn định
  if (t >= next) {
    next = t + (int64_t)PROBE_AUTO_QUERY_S * 1000000LL;
    return true;
  }
#endif
  return false;
}

}  // namespace hwprobe

#define PROBE_NEW_REQ()            hwprobe::newRequest()
#define PROBE_REQ_ID()             (hwprobe::reqId())
#define PROBE_STAGE(name)          hwprobe::stage(name)
#define PROBE_STAGE_KV(name, k, v) hwprobe::stageKV(name, k, (long)(v))
#define PROBE_STAGE_X(name, extra) hwprobe::stage(name, extra)
#define PROBE_MARKER_INIT()        hwprobe::markerInit()
#define PROBE_WARN_DECISION(d, f)  hwprobe::warnDecision(d, f)
#define PROBE_HEARTBEAT(d)         hwprobe::heartbeat(d)
#define PROBE_AUTO_QUERY_DUE()     hwprobe::autoQueryDue()

#else  // PROBE_ENABLE == 0: mọi hook rỗng, firmware như bản gốc

#define PROBE_NEW_REQ()            do {} while (0)
#define PROBE_REQ_ID()             ("")
#define PROBE_STAGE(name)          do {} while (0)
#define PROBE_STAGE_KV(name, k, v) do {} while (0)
#define PROBE_STAGE_X(name, extra) do {} while (0)
#define PROBE_MARKER_INIT()       do {} while (0)
#define PROBE_WARN_DECISION(d, f)  do {} while (0)
#define PROBE_HEARTBEAT(d)         do {} while (0)
#define PROBE_AUTO_QUERY_DUE()     (false)

#endif
