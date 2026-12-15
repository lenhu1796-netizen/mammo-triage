"""Đăng nhập đơn giản cho Streamlit: tài khoản lưu trong st.secrets, mật khẩu băm PBKDF2-SHA256.

Cấu hình (file .streamlit/secrets.toml hoặc mục Secrets trên Streamlit Cloud):
    [users]
    bacsi1 = "pbkdf2_sha256$200000$<salt>$<hash>"
Tạo chuỗi băm bằng:  python make_password_hash.py
"""
import base64
import hashlib
import hmac
import os
import time

import streamlit as st

ITERATIONS = 200_000
MAX_FAILS = 5          # số lần nhập sai liên tiếp trong một phiên
LOCK_SECONDS = 60      # thời gian khóa sau khi nhập sai quá số lần


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


def make_hash(password: str, iterations: int = ITERATIONS) -> str:
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${_b64(salt)}${_b64(dk)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, it, salt, digest = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), base64.b64decode(salt), int(it))
        return hmac.compare_digest(dk, base64.b64decode(digest))
    except Exception:
        return False


_DUMMY = make_hash("dummy-password")          # băm giả để thời gian phản hồi giống nhau khi sai tên đăng nhập


def _load_users() -> dict:
    try:
        return {str(k).strip().lower(): str(v) for k, v in dict(st.secrets["users"]).items()}
    except Exception:
        return {}


def require_login() -> str:
    """Hiện màn hình đăng nhập nếu chưa đăng nhập (và dừng trang). Trả về tên đăng nhập khi đã đăng nhập."""
    if st.session_state.get("auth_user"):
        return st.session_state["auth_user"]

    users = _load_users()
    left, mid, right = st.columns([1, 2, 1])
    with mid:
        st.title("🔐 Đăng nhập")
        st.caption("Mammo AI Triage · công cụ nghiên cứu, không dùng để chẩn đoán.")
        if not users:
            st.error("Chưa cấu hình tài khoản. Thêm mục [users] vào Secrets (xem README, phần Đăng nhập).")
            st.stop()

        now = time.time()
        locked_until = st.session_state.get("auth_locked_until", 0.0)
        if locked_until > now:
            st.warning(f"Nhập sai quá nhiều lần. Thử lại sau {int(locked_until - now) + 1} giây.")
            st.stop()

        with st.form("login_form"):
            username = st.text_input("Tên đăng nhập").strip().lower()
            password = st.text_input("Mật khẩu", type="password")
            ok = st.form_submit_button("Đăng nhập", type="primary", use_container_width=True)
        if ok:
            stored = users.get(username)
            valid = verify_password(password, stored if stored else _DUMMY) and stored is not None
            if valid:
                st.session_state["auth_user"] = username
                st.session_state["auth_fails"] = 0
                st.rerun()
            fails = st.session_state.get("auth_fails", 0) + 1
            st.session_state["auth_fails"] = fails
            if fails >= MAX_FAILS:
                st.session_state["auth_locked_until"] = time.time() + LOCK_SECONDS
                st.session_state["auth_fails"] = 0
                st.rerun()
            st.error("Sai tên đăng nhập hoặc mật khẩu.")
    st.stop()


def sidebar_user(user: str) -> None:
    """Hiện người dùng đang đăng nhập và nút đăng xuất (gọi trong khối st.sidebar)."""
    st.caption(f"👤 Đang đăng nhập: **{user}**")
    if st.button("Đăng xuất", use_container_width=True):
        st.session_state.clear()               # xóa luôn dữ liệu ca đang mở trong phiên
        st.rerun()
