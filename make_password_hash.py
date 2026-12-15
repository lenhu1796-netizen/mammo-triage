"""Tạo chuỗi băm mật khẩu để dán vào Secrets.  Chạy:  python make_password_hash.py"""
import getpass

import auth

pw = getpass.getpass("Nhập mật khẩu: ")
if len(pw) < 8:
    raise SystemExit("Mật khẩu nên có ít nhất 8 ký tự.")
if pw != getpass.getpass("Nhập lại mật khẩu: "):
    raise SystemExit("Hai lần nhập không khớp.")
print("\nDán dòng sau vào mục [users] của Secrets (đổi 'ten_dang_nhap'):\n")
print(f'ten_dang_nhap = "{auth.make_hash(pw)}"')
