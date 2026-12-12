// ESP32 nhận cảnh báo từ Mammo AI Triage: LED đỏ/vàng/xanh + còi.
// Board: ESP32 Dev Module. Không cần thư viện ngoài (WiFi.h, WebServer.h có sẵn trong core ESP32).
#include <WiFi.h>
#include <WebServer.h>

const char* WIFI_SSID = "TEN_WIFI";
const char* WIFI_PASS = "MAT_KHAU_WIFI";
const char* TOKEN     = "doi-token-nay";   // phải trùng token nhập trong app

const int PIN_RED = 25, PIN_YELLOW = 26, PIN_GREEN = 27, PIN_BUZZER = 14;  // LED qua trở 220Ω; còi active

WebServer server(80);
String curLevel = "NORMAL";
unsigned long levelSince = 0;
const unsigned long HOLD_MS = 30000;       // sau 30 s tự về trạng thái chờ (xanh)

void setLeds(bool r, bool y, bool g) {
  digitalWrite(PIN_RED, r); digitalWrite(PIN_YELLOW, y); digitalWrite(PIN_GREEN, g);
}
void beep(int times, int ms) {
  for (int i = 0; i < times; i++) { digitalWrite(PIN_BUZZER, HIGH); delay(ms); digitalWrite(PIN_BUZZER, LOW); delay(ms); }
}
void applyLevel(const String& lv) {
  curLevel = lv; levelSince = millis();
  if (lv == "HIGH")        { setLeds(1, 0, 0); beep(3, 200); }
  else if (lv == "MEDIUM") { setLeds(0, 1, 0); beep(1, 300); }
  else                     { setLeds(0, 0, 1); }
}

void handleAlert() {
  if (server.arg("token") != TOKEN) { server.send(401, "text/plain", "bad token"); return; }
  String lv = server.arg("level");
  if (lv != "HIGH" && lv != "MEDIUM" && lv != "NORMAL") { server.send(400, "text/plain", "bad level"); return; }
  Serial.printf("ALERT level=%s patient=%s score=%s n=%s\n", lv.c_str(), server.arg("patient").c_str(),
                server.arg("score").c_str(), server.arg("n").c_str());
  applyLevel(lv);
  server.send(200, "text/plain", "OK " + lv);
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_RED, OUTPUT); pinMode(PIN_YELLOW, OUTPUT); pinMode(PIN_GREEN, OUTPUT); pinMode(PIN_BUZZER, OUTPUT);
  setLeds(1, 1, 1);
  WiFi.mode(WIFI_STA); WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) { delay(400); Serial.print("."); }
  Serial.printf("\nIP ESP32: %s\n", WiFi.localIP().toString().c_str());   // nhập IP này vào app
  server.on("/alert", HTTP_POST, handleAlert);
  server.on("/ping", HTTP_GET, []() { server.send(200, "text/plain", "pong"); });
  server.begin();
  applyLevel("NORMAL");
}

void loop() {
  server.handleClient();
  if (WiFi.status() != WL_CONNECTED) WiFi.reconnect();
  if (curLevel != "NORMAL" && millis() - levelSince > HOLD_MS) applyLevel("NORMAL");
}
