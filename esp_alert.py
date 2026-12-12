"""Gửi cảnh báo mức ưu tiên từ Web App sang ESP32 qua Wi-Fi (HTTP POST, form-urlencoded).

Chỉ dùng thư viện chuẩn (urllib). Không ném lỗi ra ngoài: ESP32 mất kết nối
không được làm hỏng quá trình phân tích ảnh.
"""
from __future__ import annotations
import re
import urllib.parse
import urllib.request

LEVELS = ("CAO", "TRUNG BÌNH", "THƯỜNG")
_ASCII = {"CAO": "HIGH", "TRUNG BÌNH": "MEDIUM", "THƯỜNG": "NORMAL"}   # ESP32 nhận mã ASCII, tránh lỗi dấu


def normalize_url(host: str) -> str:
    """'192.168.1.50' -> 'http://192.168.1.50/alert'."""
    host = host.strip()
    if not host:
        return ""
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host if re.search(r"/alert/?$", host) else host.rstrip("/") + "/alert"


def send_alert(host: str, priority: str, patient: str = "", score: float = 0.0, n_lesions: int = 0,
               token: str = "", timeout: float = 3.0) -> tuple[bool, str]:
    """Trả về (thành công, thông báo). Không bao giờ ném lỗi."""
    url = normalize_url(host)
    if not url:
        return False, "Chưa nhập địa chỉ ESP32"
    if priority not in _ASCII:
        return False, f"Mức ưu tiên không hợp lệ: {priority}"
    safe_patient = re.sub(r"[^A-Za-z0-9_-]", "", patient)[:16]          # chỉ gửi mã, không gửi họ tên thật
    body = urllib.parse.urlencode({"level": _ASCII[priority], "patient": safe_patient,
                                   "score": f"{score:.2f}", "n": int(n_lesions), "token": token}).encode()
    try:
        req = urllib.request.Request(url, data=body, method="POST",
                                     headers={"Content-Type": "application/x-www-form-urlencoded"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return (200 <= r.status < 300), f"ESP32 phản hồi {r.status}: {r.read(80).decode(errors='ignore').strip()}"
    except Exception as e:
        return False, f"Không gửi được tới ESP32: {type(e).__name__}: {e}"
