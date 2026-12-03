# ESP32-CAM firmware

`ESP32_CAM_AI_Button_Detect_OCR.ino` is the complete device firmware: offline ultrasonic
collision warning (FreeRTOS sensor + buzzer tasks), one-button capture/upload to the AI
server (short press = object recognition / scene description, 1.5 s hold = text reading),
MP3 playback of the server's TTS reply, and a small local web UI.

## Build

| Item | Value |
|---|---|
| Board | AI Thinker ESP32-CAM (PSRAM enabled) |
| Core | Arduino-ESP32 **3.x** (LEDC API `ledcAttachChannel`) |
| Libraries | ArduinoJson (v7), ESP8266Audio (`AudioFileSourceHTTPStream`, `AudioGeneratorMP3`, `AudioOutputI2S`) |
| Partition scheme | Huge APP (3 MB No OTA) recommended |

1. Copy `secrets.example.h` to `secrets.h` in this folder and fill in the Wi-Fi SSID and
   password, the LAN URL of the FastAPI server (`SERVER_BASE`) and, if the server sets one,
   `API_KEY`. `secrets.h` is git-ignored and must never be committed.
2. Open the `.ino` in Arduino IDE, select the board above and upload. GPIO3 (button) is
   shared with U0RXD: release it while flashing and using the serial monitor.

## Wiring (Table I of the paper)

| Function | Pin |
|---|---|
| HY-SRF05 TRIG / ECHO | GPIO13 / GPIO14 (ECHO through a 5 V -> 3.3 V divider) |
| Passive buzzer | GPIO15, LEDC channel 6, 2.7 kHz |
| MAX98357A BCLK / LRC / DIN | GPIO4 / GPIO2 / GPIO12 |
| Push button | GPIO3 (active low, internal pull-up) |

## Constants used by the evaluation scripts

`SCAN_PERIOD_MS 60`, `ECHO_TIMEOUT_US 25000`, `MAX_DIST_CM 200`, `cm = us / 58`,
3-sample median, alert thresholds 150 / 100 / 50 cm, 20 ms buzzer re-check.
`eval/sim_latency.py` and `eval/sim_quantization.py` model exactly these values.

The only change from the device build used in the paper is that the credentials
(lines 17-25 of the original file) were moved to `secrets.h`.
