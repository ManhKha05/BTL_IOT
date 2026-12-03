// Copy this file to secrets.h (same folder) and fill in your own values.
// secrets.h is listed in .gitignore and must never be committed.
#pragma once

const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

// LAN IP of the machine running the FastAPI server (not localhost / 127.0.0.1).
const char* SERVER_BASE   = "http://192.168.1.100:8000";

// Must match API_KEY in server/.env; leave empty if the server has no API key.
const char* API_KEY       = "";
