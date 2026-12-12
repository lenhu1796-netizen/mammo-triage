"""Kiểm thử esp_alert với ESP32 giả lập (không cần phần cứng): python test_esp.py"""
import threading, urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
import esp_alert

GOT = []
class H(BaseHTTPRequestHandler):
    def do_POST(self):
        a = dict(urllib.parse.parse_qsl(self.rfile.read(int(self.headers["Content-Length"])).decode()))
        if self.path != "/alert" or a.get("token") != "tok":
            self.send_response(401); self.end_headers(); self.wfile.write(b"bad token"); return
        GOT.append(a); self.send_response(200); self.end_headers(); self.wfile.write(b"OK " + a["level"].encode())
    def log_message(self, *a): pass

srv = HTTPServer(("127.0.0.1", 0), H); port = srv.server_port
threading.Thread(target=srv.serve_forever, daemon=True).start()
host = f"127.0.0.1:{port}"

ok, m = esp_alert.send_alert(host, "CAO", "BN 03/é", 0.873, 4, "tok")
assert ok and GOT[-1] == {"level": "HIGH", "patient": "BN03", "score": "0.87", "n": "4", "token": "tok"}, (ok, m, GOT)
assert esp_alert.send_alert(host, "TRUNG BÌNH", "x", 0.3, 1, "tok")[0] and GOT[-1]["level"] == "MEDIUM"
assert not esp_alert.send_alert(host, "CAO", "x", 0.9, 1, "sai")[0]                 # sai token
assert not esp_alert.send_alert("127.0.0.1:1", "CAO", "x", 0.9, 1, "tok", timeout=1)[0]   # ESP32 tắt: không ném lỗi
assert not esp_alert.send_alert("", "CAO")[0] and not esp_alert.send_alert(host, "ABC")[0]
assert esp_alert.normalize_url("192.168.1.5") == "http://192.168.1.5/alert"
print("test_esp: tất cả PASS")
