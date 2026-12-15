"""Web App hỗ trợ phát hiện tổn thương nhũ ảnh (Mass / Suspicious Calcification).
Chỉ dùng cho nghiên cứu, không dùng chẩn đoán."""
import io
import os

import pandas as pd
import streamlit as st
from PIL import Image

from inference import MammoDetector, load_profiles, draw_result, crop_rois, load_image_gray
import auth
import batch
import db
import esp_alert

st.set_page_config(page_title="Mammo AI Triage", page_icon="🩻", layout="wide")
current_user = auth.require_login()          # chưa đăng nhập thì chỉ hiện màn hình đăng nhập
PROFILES = load_profiles()
PROFILE = "yolo11s_hn" if "yolo11s_hn" in PROFILES else next(iter(PROFILES))   # cố định 1 cấu hình mô hình, không cho chọn trên giao diện
ESP_TOKEN = os.environ.get("MAMMO_ESP_TOKEN", "doi-token-nay")                  # phải trùng TOKEN trong file .ino
PRIORITY_STYLE = {"CAO": ("🔴", "error"), "TRUNG BÌNH": ("🟠", "warning"), "THƯỜNG": ("🟢", "success")}
# Màu bảng danh sách ca: (nền cả dòng, nền ô Ưu tiên) - thấp -> trung bình -> cao = xanh -> cam -> đỏ
PRIORITY_COLOR = {"THƯỜNG": ("#1c3a2a", "#1e8449"), "TRUNG BÌNH": ("#4a3516", "#d68910"), "CAO": ("#4a1d22", "#c0392b")}


def style_priority(df_show: pd.DataFrame, priorities: pd.Series, col: str = "Ưu tiên"):
    """Tô màu từng dòng theo mức ưu tiên (priorities: giá trị gốc CAO / TRUNG BÌNH / THƯỜNG, cùng chỉ số với df_show)."""
    pos = list(df_show.columns).index(col)

    def row_style(row):
        row_bg, cell_bg = PRIORITY_COLOR.get(priorities.loc[row.name], ("", ""))
        out = [f"background-color: {row_bg}" if row_bg else "" for _ in row]
        if cell_bg:
            out[pos] = f"background-color: {cell_bg}; color: #ffffff; font-weight: 700"
        return out

    return df_show.style.apply(row_style, axis=1)


CLASS_LIST = ["Mass", "Suspicious Calcification"]
STATUS_LABEL = {"pending": "⏳ Chờ phân tích", "running": "🔄 Đang xử lý...", "done": "✅ Hoàn tất",
                "error": "❌ Lỗi", "outdated": "⚠️ Cần phân tích lại", "unreadable": "❌ Không đọc được ảnh"}


@st.cache_resource(show_spinner="Đang nạp mô hình YOLO (lần đầu hơi lâu)...")
def get_detector(profile: str):
    det = MammoDetector(profile, device="cpu")
    det.warmup()
    return det


# ------------------------- Sidebar -------------------------
with st.sidebar:
    st.header("⚙️ Cài đặt")
    page = st.radio("Trang", ["🏠 Trang chủ", "🔬 Phân tích ảnh", "📋 Danh sách ca"], label_visibility="collapsed")
    st.divider()
    profile = PROFILE
    conf = st.slider("Ngưỡng hiển thị (CONF_REPORT)", 0.05, 0.90, 0.25, 0.05,
                     help="Chỉ hiển thị tổn thương có điểm ≥ ngưỡng này (mặc định 0.25 theo báo cáo).")
    priority_high = st.slider("Ngưỡng ưu tiên CAO", 0.10, 0.95, 0.50, 0.05,
                              help="Ca có tổn thương điểm cao nhất ≥ ngưỡng này được xếp mức ưu tiên CAO.")
    if priority_high < conf:
        st.warning("Ngưỡng ưu tiên CAO thấp hơn ngưỡng hiển thị, hệ thống sẽ dùng bằng ngưỡng hiển thị.")
        priority_high = conf
    class_sel = st.multiselect("Lớp hiển thị", CLASS_LIST, default=CLASS_LIST)
    classes = tuple(i for i, n in enumerate(CLASS_LIST) if n in class_sel)
    show_crop = st.checkbox("Hiện khung cắt vùng vú", value=False)
    st.divider()
    esp_host = st.text_input("📟 Địa chỉ ESP32 (gửi cảnh báo)", placeholder="VD: 192.168.1.50",
                             help="Nhập IP ESP32 để tự động gửi mức ưu tiên chung của ca sau khi phân tích. "
                                  "Để trống nếu không dùng. Chỉ gửi mã bệnh nhân, không gửi họ tên.").strip()
    st.divider()
    auth.sidebar_user(current_user)
    st.divider()
    st.caption("⚠️ Công cụ nghiên cứu, hỗ trợ tham khảo. Không thay thế kết luận của bác sĩ.")


# ------------------------- Trang phân tích (nhiều ảnh) -------------------------
def page_analysis():
    st.title("🔬 Phân tích nhũ ảnh")
    i1, i2, i3 = st.columns([2, 3, 1])
    patient_code = i1.text_input("Mã bệnh nhân *", placeholder="VD: 03").strip()
    patient_name = i2.text_input("Họ tên", placeholder="VD: Nguyễn Thị A (hoặc ký hiệu)").strip()
    age = i3.number_input("Tuổi", min_value=0, max_value=120, value=None, step=1, placeholder="—")
    age = int(age) if age is not None else None
    st.caption("Không nhập họ tên thật nếu app chạy công khai; có thể dùng ký hiệu (VD: LM).")

    files = st.file_uploader("Tải nhũ ảnh (PNG/JPG) – có thể chọn nhiều ảnh cùng lúc", type=["png", "jpg", "jpeg"],
                             accept_multiple_files=True)
    auto = st.checkbox("Tự động phân tích lần lượt ngay sau khi tải ảnh", value=True,
                       help="Ảnh mới tải lên sẽ được phân tích tự động (cần nhập Mã bệnh nhân). "
                            "Ảnh đã có kết quả không bị chạy lại; khi đổi cài đặt, bấm nút để cập nhật.")
    if not files:
        st.info("Hãy nhập thông tin và tải lên một hoặc nhiều ảnh để bắt đầu.")
        return
    if not classes:
        st.warning("Hãy chọn ít nhất một lớp ở thanh bên.")
        return

    store = st.session_state.setdefault("batch_results", {})     # fid -> kết quả phân tích
    metas = st.session_state.setdefault("batch_meta", {})        # fid -> thông tin ảnh (kích thước, ảnh xem trước)
    settings = batch.settings_key(profile, conf, priority_high, classes)

    items, seen = [], set()                                       # (fid, tên, bytes), bỏ ảnh trùng hệt nhau
    for f in files:
        data = f.getvalue()
        fid = batch.file_id(f.name, data)
        if fid in seen:
            continue
        seen.add(fid)
        if fid not in metas:
            metas[fid] = batch.read_meta(data)
        items.append((fid, f.name, data))
    if len(items) < len(files):
        st.caption(f"Đã bỏ {len(files) - len(items)} ảnh trùng lặp.")
    readable = [t for t in items if not metas[t[0]]["error"]]
    data_of = {fid: data for fid, _n, data in items}

    def status(fid, running=None):
        if metas[fid]["error"]:
            return "unreadable"
        return "running" if fid == running else batch.status_of(store.get(fid), settings)

    def list_df(running=None):
        rows = []
        for i, fid, name, data in batch.order_files(items, store, sort_mode):
            m, it, stt = metas[fid], store.get(fid), status(fid, running)
            if stt == "unreadable":
                result = m["error"]
            elif stt == "done":
                r = it["report"]
                result = f"{PRIORITY_STYLE[r['priority']][0]} {r['priority']} · {r['top_score']:.2f} · {len(r['detections'])} tổn thương"
            elif stt == "error":
                result = it["error"]
            else:
                result = ""
            rows.append({"STT": i, "Xem trước": m["thumb"], "Tên ảnh": name,
                         "Thời gian khám": it["analyzed_at"] if it else "",
                         "Kích thước": f"{m['w']}×{m['h']}" if m["w"] else "—", "Dung lượng": batch.human_size(len(data)),
                         "Trạng thái": STATUS_LABEL[stt], "Kết quả": result})
        return pd.DataFrame(rows)

    def show_list(slot, running=None):
        slot.dataframe(list_df(running), hide_index=True,
                       column_config={"Xem trước": st.column_config.ImageColumn("Xem trước", width="small")})

    # ---- danh sách + điều khiển ----
    st.subheader(f"🗂️ Danh sách ảnh đã tải ({len(items)})")
    small = [n for fid, n, _d in items if metas[fid]["small"]]
    if small:
        st.warning(f"Ảnh quá nhỏ (<256 px), kết quả có thể không đáng tin: {', '.join(small)}")
    can_run = bool(patient_code)
    if not patient_code:
        st.warning("Vui lòng nhập **Mã bệnh nhân** (trường bắt buộc) để bắt đầu phân tích.")
    todo_new = [t for t in readable if t[0] not in store]
    todo_stale = [t for t in readable if t[0] in store and status(t[0]) != "done"]
    if last_msg := st.session_state.pop("last_run", None):
        getattr(st, last_msg[1])(f"Lần phân tích vừa xong: {last_msg[0]}")
    b1, b2, _sp = st.columns([2, 2, 5])
    run_pending = b1.button(f"🚀 Phân tích ({len(todo_new) + len(todo_stale)} ảnh)", type="primary",
                            disabled=not (can_run and (todo_new or todo_stale)),
                            help="Phân tích các ảnh chưa có kết quả, bị lỗi hoặc có kết quả cũ.")
    run_all = b2.button("🔄 Phân tích lại tất cả", disabled=not (can_run and readable))
    if run_all:
        targets = readable
    elif run_pending:
        targets = todo_new + todo_stale
    elif auto and can_run:
        targets = todo_new                  # tự động: chỉ ảnh mới, không chạy lại khi vừa đổi cài đặt
    else:
        targets = []

    sort_mode = st.radio("Sắp xếp danh sách ảnh", list(batch.SORT_MODES), format_func=batch.SORT_MODES.get,
                         horizontal=True, key="sort_mode",
                         help="Thời gian khám = thời điểm ảnh được phân tích trong app. "
                              "Ảnh chưa phân tích xếp cuối; STT là số thứ tự khi tải lên.")
    list_slot = st.empty()
    show_list(list_slot)

    # ---- chạy lần lượt từng ảnh ----
    if targets:
        try:
            det = get_detector(profile)
        except FileNotFoundError as e:
            st.error(f"{e}. Kiểm tra thư mục models/weights.")
            return
        except Exception as e:
            st.error(f"Không nạp được mô hình: {type(e).__name__}: {e}")
            return
        n = len(targets)
        with st.status(f"Đang phân tích {n} ảnh...", expanded=True) as box:
            prog = st.progress(0.0, text=f"0/{n}")
            for k, (fid, name, data) in enumerate(targets, 1):
                show_list(list_slot, running=fid)
                prog.progress((k - 1) / n, text=f"Đang xử lý {k}/{n}: {name}")
                item = batch.analyze_one(name, data, det, profile, conf, classes, priority_high)
                item["saved"] = store.get(fid, {}).get("saved", {})      # giữ dấu "đã lưu" nếu phân tích lại
                store[fid] = item
                if item["ok"]:
                    r = item["report"]
                    st.write(f"✅ [{k}/{n}] **{name}** – {PRIORITY_STYLE[r['priority']][0]} {r['priority']} · "
                             f"điểm {r['top_score']:.2f} · {len(r['detections'])} tổn thương · {r['elapsed_s']}s")
                else:
                    st.write(f"❌ [{k}/{n}] **{name}** – {item['error']}")
                show_list(list_slot)
            n_err = sum(not store[t[0]]["ok"] for t in targets)
            prog.progress(1.0, text=f"{n}/{n}")
            msg = f"Hoàn tất {n - n_err}/{n} ảnh" + (f" · {n_err} ảnh lỗi (xem cột Kết quả)" if n_err else "")
            box.update(label=msg, state="error" if n_err == n else "complete", expanded=False)
        st.session_state["last_run"] = (msg, "warning" if n_err else "success")
        st.session_state["esp_pending"] = n_err < n          # gửi cảnh báo ESP32 sau khi vẽ lại
        st.rerun()                  # vẽ lại để nhãn nút/bảng phản ánh đúng trạng thái mới

    stale = [t for t in readable if status(t[0]) == "outdated"]
    if stale:
        st.info(f"{len(stale)} ảnh đang có kết quả cũ vì ảnh/cài đặt đã thay đổi. Bấm **Phân tích** để cập nhật.")
    entries = batch.make_entries(items, metas, store, settings)
    if not entries:
        st.info("Chưa có kết quả. Nhập Mã bệnh nhân rồi bấm **Phân tích**." if not can_run else
                "Chưa có kết quả. Bấm **Phân tích** để bắt đầu.")
        return

    # ---- tổng hợp kết quả ----
    summ = batch.summarize(entries)
    who = patient_code + (f" · {patient_name}" if patient_name else "") + (f" · {age} tuổi" if age is not None else "")
    st.subheader("📊 Tổng hợp kết quả")
    st.markdown(f"**Bệnh nhân:** {who}")
    if summ["overall"]:
        icon, kind = PRIORITY_STYLE[summ["overall"]]
        extra = f" · ảnh ưu tiên CAO: {', '.join(summ['high_images'])}" if summ["overall"] == "CAO" else ""
        getattr(st, kind)(f"{icon} Mức ưu tiên chung của ca: **{summ['overall']}** · điểm cao nhất "
                          f"{summ['top_score']:.2f} (ảnh {summ['top_image']}){extra}")
    m = st.columns(6)
    m[0].metric("Ảnh đã phân tích", f"{summ['n_ok']}/{len(items)}")
    m[1].metric("🔴 CAO", summ["n_cao"])
    m[2].metric("🟠 Trung bình", summ["n_tb"])
    m[3].metric("🟢 Thường", summ["n_thuong"])
    m[4].metric("Tổng tổn thương", summ["n_lesions"], help=f"Mass: {summ['n_mass']} · Calc: {summ['n_calc']}")
    m[5].metric("❌ Lỗi", summ["n_error"])
    if summ["overall"]:
        def push_esp():
            ok, info_msg = esp_alert.send_alert(esp_host, summ["overall"], patient_code, summ["top_score"],
                                                summ["n_lesions"], ESP_TOKEN)
            (st.success if ok else st.warning)(f"📟 ESP32: {info_msg}")
        if st.session_state.pop("esp_pending", False) and esp_host:
            push_esp()                                       # tự động gửi sau lượt phân tích vừa xong
        if st.button("📟 Gửi cảnh báo tới ESP32", disabled=not esp_host,
                     help="Gửi mức ưu tiên chung của ca tới ESP32 (nhập địa chỉ ở thanh bên)."):
            push_esp()
    st.caption("Sắp xếp: ưu tiên cao lên đầu, rồi điểm cao nhất.")
    st.dataframe(pd.DataFrame(batch.summary_rows(entries), columns=batch.SUMMARY_COLS), hide_index=True)

    # ---- chi tiết từng ảnh ----
    ok_entries = [e for e in batch.sort_entries(entries) if e["ok"]]
    if ok_entries:
        st.subheader("🔍 Chi tiết từng ảnh")
        by_fid = {e["fid"]: e for e in ok_entries}
        pick = st.selectbox("Chọn ảnh", list(by_fid), key="detail_pick",
                            format_func=lambda f: f"{by_fid[f]['index']}. {by_fid[f]['name']} · "
                                                  f"{PRIORITY_STYLE[by_fid[f]['report']['priority']][0]} "
                                                  f"{by_fid[f]['report']['priority']} ({by_fid[f]['report']['top_score']:.2f})")
        res = store[pick]["res"]
        arr = load_image_gray(io.BytesIO(data_of[pick]))
        H, W = arr.shape
        overlay = draw_result(arr, res, show_crop)
        left, right = st.columns(2)
        left.subheader("Ảnh gốc")
        left.image(arr, caption=f"{W}×{H} px")
        right.subheader("Kết quả phát hiện")
        right.image(overlay)
        icon, kind = PRIORITY_STYLE[res.priority]
        getattr(st, kind)(f"{icon} Mức ưu tiên: **{res.priority}** · điểm cao nhất {res.top_score:.2f} "
                          f"· {len(res.detections)} tổn thương · {res.elapsed_s:.1f}s")
        if res.detections:
            st.dataframe(pd.DataFrame([{"Lớp": d.cls_name, "Điểm": round(d.score, 3), "x1": int(d.box[0]),
                                        "y1": int(d.box[1]), "x2": int(d.box[2]), "y2": int(d.box[3])}
                                       for d in res.detections]), hide_index=True)
            st.markdown("**Vùng quan tâm (ROI)**")
            rois = crop_rois(arr, res)[:8]
            cols = st.columns(min(4, max(1, len(rois))))
            for i, (d, roi) in enumerate(rois):
                cols[i % len(cols)].image(roi, caption=f"{d.cls_name.split()[0]} {d.score:.2f}")
        else:
            st.info("Không có tổn thương nào vượt ngưỡng hiển thị. Thử hạ ngưỡng ở thanh bên.")
        buf = io.BytesIO()
        Image.fromarray(overlay).save(buf, format="PNG")
        st.download_button("🖼️ Tải ảnh kết quả này (PNG)", buf.getvalue(),
                           f"ketqua_{batch.safe_name(patient_code)}_{batch.safe_name(by_fid[pick]['name'].rsplit('.', 1)[0])}.png", "image/png")

    # ---- xuất báo cáo tổng hợp ----
    st.subheader("📤 Xuất báo cáo tổng hợp")
    patient = {"code": patient_code}                      # báo cáo xuất ra không kèm họ tên, tuổi
    info = batch.make_info(profile, PROFILES[profile]["label"], conf, priority_high, [CLASS_LIST[i] for i in classes])
    base = f"baocao_{batch.safe_name(patient_code)}_{info['created_at'][:10]}"
    if summ["n_ok"] < len(items):
        st.caption(f"Báo cáo gồm {len(entries)}/{len(items)} ảnh đã có kết quả với cài đặt hiện tại.")
    st.caption("Báo cáo xuất ra không kèm họ tên và tuổi; chỉ có mã bệnh nhân.")
    x1, x2, x3, x4, x5 = st.columns(5)
    x1.download_button("📄 Báo cáo (HTML)", batch.build_html(entries, patient, info), f"{base}.html", "text/html",
                       help="Mở bằng trình duyệt; in (Ctrl+P) → Lưu thành PDF nếu cần.")
    x2.download_button("📦 Gói đầy đủ (ZIP)", batch.build_zip(entries, patient, info), f"{base}.zip", "application/zip",
                       help="HTML + JSON + 2 file CSV + ảnh kết quả đã vẽ khung.")
    x3.download_button("📊 Tổng hợp (CSV)", batch.build_summary_csv(entries), f"{base}_tonghop.csv", "text/csv")
    x4.download_button("🔬 Tổn thương (CSV)", batch.build_detections_csv(entries), f"{base}_tonthuong.csv", "text/csv")
    x5.download_button("{ } Báo cáo (JSON)", batch.build_json(entries, patient, info), f"{base}.json", "application/json")

    # ---- lưu vào danh sách ca ----
    st.subheader("💾 Lưu vào danh sách ca")
    st.caption("Lưu cục bộ trong file data/mammo.db: mỗi ảnh là một ca riêng, cùng thông tin bệnh nhân ở trên. "
               "Ảnh được lưu đúng như kết quả đã phân tích (có khung phát hiện).")
    unsaved = [e for e in ok_entries if patient_code not in store[e["fid"]]["saved"]]
    with st.form("save_batch"):
        auto_on = st.checkbox("Tự động nhập ghi chú theo mức độ phát hiện của từng ảnh", value=True)
        note = st.text_area("Ghi chú thêm (áp dụng cho các ảnh được lưu)", height=70)
        if unsaved and auto_on:
            st.caption("Ghi chú tự động sẽ lưu:")
            for e in unsaved:
                st.caption(f"• {e['name']}: {batch.auto_note(e['report'])}")
        go = st.form_submit_button(f"💾 Lưu {len(unsaved)} ảnh chưa lưu vào danh sách", disabled=not unsaved)
    if go:
        if not patient_code:
            st.error("Cần nhập Mã bệnh nhân trước khi lưu.")
        else:
            for e in unsaved:
                it = store[e["fid"]]
                full_note = "\n".join(x for x in (batch.auto_note(e["report"]) if auto_on else "", note.strip()) if x)
                it["saved"][patient_code] = db.add_case(e["report"], it["overlay_jpg"], patient_code, patient_name,
                                                        full_note, age=age)
            st.success(f"Đã lưu {len(unsaved)} ảnh (mã bệnh nhân {patient_code}). Xem ở trang 📋 Danh sách ca.")
    elif not unsaved:
        st.caption("Tất cả ảnh đã được lưu cho mã bệnh nhân này.")


# ------------------------- Trang chủ -------------------------
if page == "🏠 Trang chủ":
    st.title("🩻 Mammo AI Triage")
    st.warning("⚠️ **Cảnh báo:** đây là công cụ nghiên cứu, chỉ hỗ trợ tham khảo và **không dùng để chẩn đoán**. "
               "Mô hình có thể bỏ sót tổn thương hoặc báo động giả; mọi kết quả phải được bác sĩ chuyên khoa xem xét. "
               "Không nhập họ tên thật nếu app chạy công khai.")
    st.subheader("Cách sử dụng")
    st.markdown("1. Chọn **🔬 Phân tích ảnh** ở thanh bên.\n"
                "2. Nhập **Mã bệnh nhân** (bắt buộc), họ tên, tuổi và tải **một hoặc nhiều** ảnh nhũ ảnh (PNG/JPG).\n"
                "3. Ứng dụng **tự động phân tích lần lượt từng ảnh**, hiển thị trạng thái xử lý của từng ảnh.\n"
                "4. Xem **tổng hợp kết quả** của cả ca và chi tiết từng ảnh (khung phát hiện, ROI).\n"
                "5. **Xuất báo cáo tổng hợp** (HTML/ZIP/CSV/JSON, không kèm họ tên và tuổi) hoặc lưu từng ảnh vào danh sách ca.\n"
                "6. Nhập **địa chỉ ESP32** ở thanh bên (nếu có) để nhận cảnh báo mức ưu tiên bằng đèn/còi.")
    st.subheader("Mức ưu tiên (theo ngưỡng đang chọn ở thanh bên)")
    st.markdown(f"- 🔴 **CAO**: điểm cao nhất ≥ {priority_high:.2f}\n"
                f"- 🟠 **TRUNG BÌNH**: ≥ {conf:.2f} nhưng < {priority_high:.2f}\n"
                f"- 🟢 **THƯỜNG**: không có phát hiện nào ≥ {conf:.2f}\n\n"
                "Mức ưu tiên chung của ca là mức cao nhất trong các ảnh đã phân tích.")

elif page == "🔬 Phân tích ảnh":
    page_analysis()

# ------------------------- Trang danh sách ca -------------------------
else:
    st.title("📋 Danh sách ca đã lưu")
    allc = db.list_cases()
    m1, m2, m3 = st.columns(3)
    m1.metric("Tổng số ca", len(allc))
    m2.metric("🔴 Ưu tiên CAO", sum(r["priority"] == "CAO" for r in allc))
    m3.metric("🟠 Trung bình", sum(r["priority"] == "TRUNG BÌNH" for r in allc))
    if not allc:
        st.info("Chưa có ca nào. Phân tích một ảnh rồi bấm **Lưu vào danh sách**.")
        st.stop()

    f1, f2 = st.columns([2, 1])
    search = f1.text_input("🔎 Tìm theo mã bệnh nhân, họ tên, tên ảnh, ghi chú")
    pri = f2.multiselect("Mức ưu tiên", ["CAO", "TRUNG BÌNH", "THƯỜNG"], default=["CAO", "TRUNG BÌNH", "THƯỜNG"])
    order = st.radio("Sắp xếp", list(db.ORDERS), format_func=db.ORDERS.get, horizontal=True, key="case_order",
                     help="Thời gian khám = thời điểm ảnh được phân tích trong app (ca cũ chưa có thì lấy thời điểm lưu).")
    rows = db.list_cases(pri, search, order=order)
    st.caption(f"{len(rows)} ca (sắp xếp theo: {db.ORDERS[order].lower()}).")
    if rows:
        df_all = pd.DataFrame(rows).rename(columns={
            "id": "ID", "exam_time": "Thời gian khám", "created_at": "Thời gian lưu", "case_code": "Mã bệnh nhân", "patient_name": "Họ tên", "age": "Tuổi",
            "image_name": "Ảnh", "profile": "Mô hình", "priority": "Ưu tiên", "top_score": "Điểm cao nhất",
            "n_det": "Số tổn thương", "note": "Ghi chú"}).drop(columns=["Mô hình"])   # ẩn cột mô hình
        st.caption("🟢 Thường  ·  🟠 Trung bình  ·  🔴 Cao  (dòng được tô màu theo mức ưu tiên)")
        df_show = df_all.copy()
        df_show["Ưu tiên"] = df_show["Ưu tiên"].map(lambda p: f"{PRIORITY_STYLE[p][0]} {p}")
        st.dataframe(style_priority(df_show, df_all["Ưu tiên"]), hide_index=True)
        st.download_button("⬇️ Xuất danh sách (CSV)", df_all.to_csv(index=False).encode("utf-8-sig"),
                           "danh_sach_ca.csv", "text/csv")

        st.subheader("Chi tiết ca")
        label = {r["id"]: f"{PRIORITY_STYLE[r['priority']][0]} #{r['id']} · {r['case_code'] or 'không mã'} · {r['patient_name'] or '—'} · {r['priority']} · {r['exam_time']}"
                 for r in rows}
        pick = st.selectbox("Chọn ca", list(label), format_func=label.get)
        case = db.get_case(pick)
        if case:
            a, b = st.columns(2)
            if case["overlay_jpg"]:
                a.image(case["overlay_jpg"], caption=f"{case['image_name']} ({case['width']}×{case['height']})")
            icon, kind = PRIORITY_STYLE.get(case["priority"], ("", "info"))
            getattr(b, kind)(f"{icon} Ưu tiên: **{case['priority']}** · điểm cao nhất {case['top_score']:.2f} · {case['n_det']} tổn thương")
            b.caption(f"Ngưỡng hiển thị {case['conf']}")
            if case["detections"]:
                b.dataframe(pd.DataFrame([{"Lớp": d["class"], "Điểm": d["score"], "Box (x1,y1,x2,y2)": str(d["box_xyxy"])}
                                          for d in case["detections"]]), hide_index=True)
            with b.form(f"edit_{pick}"):
                ec = st.text_input("Mã bệnh nhân", case["case_code"] or "")
                en = st.text_input("Họ tên", case["patient_name"] or "")
                ea = st.number_input("Tuổi", min_value=0, max_value=120, value=case["age"], step=1, placeholder="—")
                eno = st.text_area("Ghi chú", case["note"] or "", height=70)
                if st.form_submit_button("💾 Cập nhật"):
                    if not ec.strip():
                        st.error("Mã bệnh nhân không được để trống.")
                    else:
                        db.update_case(pick, ec, en, eno, age=int(ea) if ea is not None else None)
                        st.success("Đã cập nhật.")
                        st.rerun()
            confirm = b.checkbox("Tôi muốn xóa ca này", key=f"cf_{pick}")
            if b.button("🗑️ Xóa ca", disabled=not confirm):
                db.delete_case(pick)
                st.rerun()

    with st.expander("⚠️ Xóa toàn bộ danh sách"):
        ok = st.checkbox("Tôi hiểu thao tác này không thể hoàn tác")
        if st.button("Xóa tất cả", disabled=not ok):
            db.delete_all()
            st.rerun()
