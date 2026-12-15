"""Web App hỗ trợ phát hiện tổn thương nhũ ảnh (Mass / Suspicious Calcification) & phân luồng ưu tiên.
Chỉ dùng cho nghiên cứu, không dùng chẩn đoán."""
import hashlib
import io
import os

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from inference import (
    MammoDetector,
    STD_VIEWS,
    VIEWS,
    crop_roi_dicts,
    crop_rois,
    draw_detections_on_gray,
    draw_result,
    enhance_gray,
    guess_view,
    load_image_gray,
    load_profiles,
)
import auth
import batch
import db
import esp_alert

st.set_page_config(page_title="Mammo AI Triage", page_icon="🩻", layout="wide")
current_user = auth.require_login()          # chưa đăng nhập thì chỉ hiện màn hình đăng nhập
PROFILES = load_profiles()
PROFILE = "yolo11s_hn" if "yolo11s_hn" in PROFILES else next(iter(PROFILES))


def _get_esp_token() -> str:
    try:
        if "MAMMO_ESP_TOKEN" in st.secrets:
            return str(st.secrets["MAMMO_ESP_TOKEN"])
    except Exception:
        pass
    return os.environ.get("MAMMO_ESP_TOKEN", "doi-token-nay")


ESP_TOKEN = _get_esp_token()
PRIORITY_STYLE = {"CAO": ("🔴", "error"), "TRUNG BÌNH": ("🟠", "warning"), "THƯỜNG": ("🟢", "success")}
STATUS_BADGE = {"Chờ đọc": "⏳ Chờ đọc", "Đang đọc": "👁️ Đang đọc", "Đã đọc": "✅ Đã đọc"}
# Màu bảng hàng đợi: (nền cả dòng, nền ô Ưu tiên)
PRIORITY_COLOR = {
    "THƯỜNG": ("#1c3a2a", "#1e8449"),
    "TRUNG BÌNH": ("#4a3516", "#d68910"),
    "CAO": ("#4a1d22", "#c0392b"),
}
CLASS_LIST = ["Mass", "Suspicious Calcification"]
STATUS_LABEL = {
    "pending": "⏳ Chờ phân tích",
    "running": "🔄 Đang xử lý...",
    "done": "✅ Hoàn tất",
    "error": "❌ Lỗi",
    "outdated": "⚠️ Cần phân tích lại",
    "unreadable": "❌ Không đọc được ảnh",
}


def style_priority(df_show: pd.DataFrame, priorities: pd.Series, col: str = "Ưu tiên"):
    """Tô màu từng dòng theo mức ưu tiên (giữ độ tương phản chữ sáng rõ ràng)."""
    pos = list(df_show.columns).index(col)

    def row_style(row):
        row_bg, cell_bg = PRIORITY_COLOR.get(priorities.loc[row.name], ("", ""))
        out = [f"background-color: {row_bg}; color: #f8f9fa" if row_bg else "" for _ in row]
        if cell_bg:
            out[pos] = f"background-color: {cell_bg}; color: #ffffff; font-weight: 700"
        return out

    return df_show.style.apply(row_style, axis=1)


@st.cache_resource(show_spinner="Đang nạp mô hình YOLO (lần đầu hơi lâu)...")
def get_detector(profile: str):
    det = MammoDetector(profile, device="cpu")
    det.warmup()
    return det


def _viewer_controls(prefix: str) -> tuple[bool, bool, float, bool]:
    """Thanh công cụ soi ảnh cho bác sĩ: Ẩn/hiện box + tăng tương phản CLAHE + Đảo màu."""
    c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
    show_boxes = c1.checkbox("Hiện khung phát hiện (Box)", value=True, key=f"{prefix}_show_box")
    use_clahe = c2.checkbox(
        "Tăng tương phản CLAHE",
        value=False,
        key=f"{prefix}_clahe",
        help="Tăng tương phản cục bộ để nhìn rõ cụm vi vôi hóa và mô vú dày.",
    )
    clip = c3.select_slider(
        "Mức CLAHE",
        options=[1.5, 2.5, 3.5, 5.0],
        value=2.5,
        disabled=not use_clahe,
        key=f"{prefix}_clip",
    )
    invert = c4.checkbox(
        "Đảo màu (Âm bản)",
        value=False,
        key=f"{prefix}_inv",
        help="Đảo đen/trắng để dễ quan sát các chấm vi vôi hóa.",
    )
    return show_boxes, use_clahe, float(clip), invert


def _decode_gray_bytes(blob: bytes) -> np.ndarray | None:
    if not blob:
        return None
    return load_image_gray(io.BytesIO(blob))


def _render_saved_film(film: dict, show_boxes: bool, use_clahe: bool, clip: float, invert: bool, show_crop: bool = False):
    """Dựng ảnh xem cho 1 phim từ DB (ưu tiên orig_jpg để ẩn/hiện box và CLAHE chính xác)."""
    has_orig = bool(film.get("orig_jpg"))
    raw_bytes = film["orig_jpg"] if has_orig else film.get("overlay_jpg")
    arr = _decode_gray_bytes(raw_bytes)
    if arr is None:
        return None, None, has_orig
    enhanced = enhance_gray(arr, use_clahe=use_clahe, clip_limit=clip, invert=invert)
    orig_wh = (int(film["width"]), int(film["height"])) if film.get("width") and film.get("height") else None
    if has_orig:
        rendered = draw_detections_on_gray(
            enhanced,
            film.get("detections") or [],
            orig_size=orig_wh,
            show_boxes=show_boxes,
            show_crop=False,
        )
    else:
        # Ca cũ chưa có orig_jpg: giữ box cũ trên ảnh, vẫn áp dụng được CLAHE/Invert
        rendered = np.stack([enhanced] * 3, axis=-1) if enhanced.ndim == 2 else enhanced
    return enhanced, rendered, has_orig


def _view_coverage_text(assigned_views: list[str]) -> tuple[str, list[str]]:
    counts = {v: assigned_views.count(v) for v in STD_VIEWS}
    parts = [f"{'✅' if counts[v] else '⬜'} {v}" + (f" (×{counts[v]})" if counts[v] > 1 else "") for v in STD_VIEWS]
    dups = [v for v, c in counts.items() if c > 1]
    return "  ·  ".join(parts), dups


# ------------------------- Sidebar -------------------------
with st.sidebar:
    st.header("⚙️ Cài đặt")
    page = st.radio(
        "Trang",
        ["🏠 Trang chủ", "🔬 Phân tích ca khám", "📋 Hàng đợi ưu tiên"],
        label_visibility="collapsed",
    )
    st.divider()
    profile = PROFILE
    conf = st.slider(
        "Ngưỡng hiển thị (CONF_REPORT)",
        0.05,
        0.90,
        0.25,
        0.05,
        help="Chỉ hiển thị tổn thương có điểm ≥ ngưỡng này (mặc định 0.25 theo báo cáo).",
    )
    priority_high = st.slider(
        "Ngưỡng ưu tiên CAO",
        0.10,
        0.95,
        0.50,
        0.05,
        help="Ca có tổn thương điểm cao nhất ≥ ngưỡng này được xếp mức ưu tiên CAO.",
    )
    if priority_high < conf:
        st.warning("Ngưỡng ưu tiên CAO thấp hơn ngưỡng hiển thị, hệ thống sẽ dùng bằng ngưỡng hiển thị.")
        priority_high = conf
    class_sel = st.multiselect("Lớp hiển thị", CLASS_LIST, default=CLASS_LIST)
    classes = tuple(i for i, n in enumerate(CLASS_LIST) if n in class_sel)
    show_crop = st.checkbox("Hiện khung cắt vùng vú", value=False)
    st.divider()
    with st.expander("📟 Cảnh báo ESP32 (tùy chọn)", expanded=False):
        esp_host = st.text_input(
            "Địa chỉ IP ESP32",
            placeholder="VD: 192.168.1.50",
            help="Tùy chọn nếu kết nối trạm phần cứng LAN. Để trống nếu chỉ dùng Web App.",
        ).strip()
    st.divider()
    auth.sidebar_user(current_user)
    st.divider()
    st.caption("⚠️ Công cụ nghiên cứu, hỗ trợ tham khảo. Không thay thế kết luận của bác sĩ.")


# ------------------------- Trang phân tích ca khám (4 phim) -------------------------
def page_analysis():
    st.title("🔬 Phân tích ca khám nhũ ảnh")
    i1, i2, i3 = st.columns([2, 3, 1])
    patient_code = i1.text_input("Mã bệnh nhân / Mã ca *", placeholder="VD: 03").strip()
    patient_name = i2.text_input("Họ tên", placeholder="VD: Nguyễn Thị A (hoặc ký hiệu)").strip()
    age = i3.number_input("Tuổi", min_value=0, max_value=120, value=None, step=1, placeholder="—")
    age = int(age) if age is not None else None
    st.caption("Không nhập họ tên thật nếu app chạy công khai; có thể dùng ký hiệu (VD: LM).")

    files = st.file_uploader(
        "Tải bộ phim của ca khám (PNG/JPG – chuẩn 4 phim: L-CC, L-MLO, R-CC, R-MLO, hoặc tải nhiều ảnh cùng lúc)",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )
    auto = st.checkbox(
        "Tự động phân tích lần lượt ngay sau khi tải ảnh",
        value=True,
        help="Ảnh mới tải lên sẽ được phân tích tự động (cần nhập Mã bệnh nhân). "
        "Ảnh đã có kết quả không bị chạy lại; khi đổi cài đặt, bấm nút để cập nhật.",
    )
    if not files:
        st.info("Hãy nhập Mã bệnh nhân và tải lên các phim nhũ ảnh (L-CC, L-MLO, R-CC, R-MLO) để bắt đầu.")
        return
    if not classes:
        st.warning("Hãy chọn ít nhất một lớp ở thanh bên.")
        return

    store = st.session_state.setdefault("batch_results", {})     # fid -> kết quả phân tích
    metas = st.session_state.setdefault("batch_meta", {})        # fid -> thông tin ảnh
    views = st.session_state.setdefault("batch_views", {})       # fid -> thế chụp chuẩn
    settings = batch.settings_key(profile, conf, priority_high, classes)

    items, seen = [], set()
    for f in files:
        data = f.getvalue()
        fid = batch.file_id(f.name, data)
        if fid in seen:
            continue
        seen.add(fid)
        if fid not in metas:
            metas[fid] = batch.read_meta(data)
        if fid not in views:
            views[fid] = guess_view(f.name)
        items.append((fid, f.name, data))
    if len(items) < len(files):
        st.caption(f"Đã bỏ {len(files) - len(items)} ảnh trùng lặp.")

    readable = [t for t in items if not metas[t[0]]["error"]]
    data_of = {fid: data for fid, _n, data in items}
    hash_of = {fid: hashlib.sha256(data).hexdigest()[:16] for fid, _n, data in items}

    # ---- gán thế chụp cho từng ảnh trong ca ----
    view_opts = ["", *VIEWS]
    with st.expander("🧭 Gán thế chụp chuẩn cho ca khám (L-CC, L-MLO, R-CC, R-MLO)", expanded=len(items) <= 6):
        cov_txt, dup_views = _view_coverage_text([views.get(fid, "") for fid, _n, _d in items])
        st.markdown(f"**Đủ 4 thế chụp chuẩn:** {cov_txt}")
        if dup_views:
            st.warning(f"Có thế chụp bị chọn trùng trong cùng ca: {', '.join(dup_views)}.")
        if len(items) <= 4 and st.button("✨ Gán nhanh 4 phim theo thứ tự L-CC → L-MLO → R-CC → R-MLO"):
            for idx, (fid, _name, _data) in enumerate(items):
                views[fid] = STD_VIEWS[idx]
                st.session_state[f"vp_{fid}"] = STD_VIEWS[idx]
            st.rerun()
        vcols = st.columns(min(4, max(1, len(items))))
        for idx, (fid, name, _data) in enumerate(items):
            cur_v = views.get(fid, "")
            sel_idx = view_opts.index(cur_v) if cur_v in view_opts else 0
            picked = vcols[idx % len(vcols)].selectbox(
                f"{idx + 1}. {name[:24]}",
                view_opts,
                index=sel_idx,
                format_func=lambda v: "— Chưa gán —" if v == "" else v,
                key=f"vp_{fid}",
            )
            views[fid] = picked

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
            rows.append({
                "STT": i,
                "Xem trước": m["thumb"],
                "Tên ảnh": name,
                "Thế chụp": views.get(fid) or "—",
                "Thời gian khám": it["analyzed_at"] if it else "",
                "Kích thước": f"{m['w']}×{m['h']}" if m["w"] else "—",
                "Dung lượng": batch.human_size(len(data)),
                "Trạng thái": STATUS_LABEL[stt],
                "Kết quả": result,
            })
        return pd.DataFrame(rows)

    def show_list(slot, running=None):
        slot.dataframe(
            list_df(running),
            hide_index=True,
            column_config={"Xem trước": st.column_config.ImageColumn("Xem trước", width="small")},
        )

    # ---- danh sách + điều khiển ----
    st.subheader(f"🗂️ Danh sách phim đã tải ({len(items)})")
    small = [n for fid, n, _d in items if metas[fid]["small"]]
    if small:
        st.warning(f"Ảnh quá nhỏ (<256 px), kết quả có thể không đáng tin: {', '.join(small)}")
    can_run = bool(patient_code)
    if not patient_code:
        st.warning("Vui lòng nhập **Mã bệnh nhân / Mã ca** (trường bắt buộc) để bắt đầu phân tích.")
    todo_new = [t for t in readable if t[0] not in store]
    todo_stale = [t for t in readable if t[0] in store and status(t[0]) != "done"]
    if last_msg := st.session_state.pop("last_run", None):
        getattr(st, last_msg[1])(f"Lần phân tích vừa xong: {last_msg[0]}")
    b1, b2, _sp = st.columns([2, 2, 5])
    run_pending = b1.button(
        f"🚀 Phân tích ({len(todo_new) + len(todo_stale)} ảnh)",
        type="primary",
        disabled=not (can_run and (todo_new or todo_stale)),
        help="Phân tích các ảnh chưa có kết quả, bị lỗi hoặc có kết quả cũ.",
    )
    run_all = b2.button("🔄 Phân tích lại tất cả", disabled=not (can_run and readable))
    if run_all:
        targets = readable
    elif run_pending:
        targets = todo_new + todo_stale
    elif auto and can_run:
        targets = todo_new
    else:
        targets = []

    sort_mode = st.radio(
        "Sắp xếp danh sách ảnh",
        list(batch.SORT_MODES),
        format_func=batch.SORT_MODES.get,
        horizontal=True,
        key="sort_mode",
        help="Thời gian khám = thời điểm ảnh được phân tích trong app. Ảnh chưa phân tích xếp cuối.",
    )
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
                item["saved"] = store.get(fid, {}).get("saved", {})
                store[fid] = item
                if item["ok"]:
                    r = item["report"]
                    st.write(
                        f"✅ [{k}/{n}] **{name}** – {PRIORITY_STYLE[r['priority']][0]} {r['priority']} · "
                        f"điểm {r['top_score']:.2f} · {len(r['detections'])} tổn thương · {r['elapsed_s']}s"
                    )
                else:
                    st.write(f"❌ [{k}/{n}] **{name}** – {item['error']}")
                show_list(list_slot)
            n_err = sum(not store[t[0]]["ok"] for t in targets)
            prog.progress(1.0, text=f"{n}/{n}")
            msg = f"Hoàn tất {n - n_err}/{n} ảnh" + (f" · {n_err} ảnh lỗi (xem cột Kết quả)" if n_err else "")
            box.update(label=msg, state="error" if n_err == n else "complete", expanded=False)
        st.session_state["last_run"] = (msg, "warning" if n_err else "success")
        st.session_state["esp_pending"] = n_err < n
        st.rerun()

    stale = [t for t in readable if status(t[0]) == "outdated"]
    if stale:
        st.info(f"{len(stale)} ảnh đang có kết quả cũ vì ảnh/cài đặt đã thay đổi. Bấm **Phân tích** để cập nhật.")
    entries = batch.make_entries(items, metas, store, settings, views=views)
    if not entries:
        st.info(
            "Chưa có kết quả. Nhập Mã bệnh nhân rồi bấm **Phân tích**."
            if not can_run
            else "Chưa có kết quả. Bấm **Phân tích** để bắt đầu."
        )
        return

    # ---- tổng hợp kết quả Ca khám ----
    summ = batch.summarize(entries)
    who = patient_code + (f" · {patient_name}" if patient_name else "") + (f" · {age} tuổi" if age is not None else "")
    st.subheader("📊 Tổng hợp Ca khám")
    st.markdown(f"**Ca khám / Bệnh nhân:** {who}")
    if summ["overall"]:
        icon, kind = PRIORITY_STYLE[summ["overall"]]
        extra = f" · phim ưu tiên CAO: {', '.join(summ['high_images'])}" if summ["overall"] == "CAO" else ""
        getattr(st, kind)(
            f"{icon} Mức ưu tiên chung của ca: **{summ['overall']}** · điểm cao nhất "
            f"{summ['top_score']:.2f} (phim {summ['top_image']}){extra}"
        )
    m = st.columns(6)
    m[0].metric("Phim đã phân tích", f"{summ['n_ok']}/{len(items)}")
    m[1].metric("🔴 CAO", summ["n_cao"])
    m[2].metric("🟠 Trung bình", summ["n_tb"])
    m[3].metric("🟢 Thường", summ["n_thuong"])
    m[4].metric("Tổng tổn thương", summ["n_lesions"], help=f"Mass: {summ['n_mass']} · Calc: {summ['n_calc']}")
    m[5].metric("❌ Lỗi", summ["n_error"])

    if summ["overall"] and esp_host:
        def push_esp():
            ok, info_msg = esp_alert.send_alert(
                esp_host, summ["overall"], patient_code, summ["top_score"], summ["n_lesions"], ESP_TOKEN
            )
            (st.success if ok else st.warning)(f"📟 ESP32: {info_msg}")

        if st.session_state.pop("esp_pending", False):
            push_esp()
        if st.button("📟 Gửi cảnh báo tới ESP32"):
            push_esp()
    else:
        st.session_state.pop("esp_pending", None)

    st.caption("Sắp xếp: ưu tiên cao lên đầu, rồi điểm cao nhất.")
    st.dataframe(pd.DataFrame(batch.summary_rows(entries), columns=batch.SUMMARY_COLS), hide_index=True)

    # ---- soi tổn thương + xem đối xứng 4 phim ----
    ok_entries = [e for e in batch.sort_entries(entries) if e["ok"]]
    if ok_entries:
        st.subheader("🔍 Soi phim & tổn thương")
        show_boxes, use_clahe, clahe_clip, invert = _viewer_controls("batch_view")

        # Chế độ đối xứng 4 phim chuẩn (Hanging protocol: R bên trái màn hình, L bên phải màn hình)
        by_std = {}
        for e in ok_entries:
            vp = e.get("view")
            if vp in STD_VIEWS and vp not in by_std:
                by_std[vp] = e
        if len(by_std) >= 2:
            with st.expander("🩻 Xem đối xứng 4 phim chuẩn (R-CC | L-CC · R-MLO | L-MLO)", expanded=True):
                for row_views in (("R-CC", "L-CC"), ("R-MLO", "L-MLO")):
                    c_r, c_l = st.columns(2)
                    for col_ui, vp in zip((c_r, c_l), row_views):
                        ent = by_std.get(vp)
                        if not ent:
                            col_ui.info(f"**{vp}** — chưa có phim")
                            continue
                        arr_v = load_image_gray(io.BytesIO(data_of[ent["fid"]]))
                        enh_v = enhance_gray(arr_v, use_clahe=use_clahe, clip_limit=clahe_clip, invert=invert)
                        res_v = store[ent["fid"]]["res"]
                        vis_v = draw_result(enh_v, res_v, show_crop=show_crop, show_boxes=show_boxes)
                        pri = res_v.priority
                        col_ui.image(
                            vis_v,
                            caption=f"{vp} · {PRIORITY_STYLE[pri][0]} {pri} ({res_v.top_score:.2f}, {len(res_v.detections)} tổn thương)",
                        )

        by_fid = {e["fid"]: e for e in ok_entries}
        pick = st.selectbox(
            "Chọn phim soi chi tiết",
            list(by_fid),
            key="detail_pick",
            format_func=lambda f: (
                f"{by_fid[f]['index']}. "
                + (f"[{by_fid[f]['view']}] " if by_fid[f].get("view") else "")
                + f"{by_fid[f]['name']} · "
                f"{PRIORITY_STYLE[by_fid[f]['report']['priority']][0]} "
                f"{by_fid[f]['report']['priority']} ({by_fid[f]['report']['top_score']:.2f})"
            ),
        )
        res = store[pick]["res"]
        arr = load_image_gray(io.BytesIO(data_of[pick]))
        H, W = arr.shape
        enhanced = enhance_gray(arr, use_clahe=use_clahe, clip_limit=clahe_clip, invert=invert)
        overlay = draw_result(enhanced, res, show_crop=show_crop, show_boxes=show_boxes)
        left, right = st.columns(2)
        left.subheader("Ảnh gốc (có CLAHE/Âm bản)" if (use_clahe or invert) else "Ảnh gốc")
        left.image(enhanced, caption=f"{W}×{H} px")
        right.subheader("Ảnh kèm khung phát hiện" if show_boxes else "Ảnh đã ẩn khung (Soi mô)")
        right.image(overlay)
        icon, kind = PRIORITY_STYLE[res.priority]
        getattr(st, kind)(
            f"{icon} Mức ưu tiên: **{res.priority}** · điểm cao nhất {res.top_score:.2f} "
            f"· {len(res.detections)} tổn thương · {res.elapsed_s:.1f}s"
        )
        if res.detections:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Lớp": d.cls_name,
                            "Điểm": round(d.score, 3),
                            "x1": int(d.box[0]),
                            "y1": int(d.box[1]),
                            "x2": int(d.box[2]),
                            "y2": int(d.box[3]),
                        }
                        for d in res.detections
                    ]
                ),
                hide_index=True,
            )
            st.markdown("**Vùng quan tâm (ROI)**" + (" *(đã áp dụng CLAHE/Âm bản)*" if (use_clahe or invert) else ""))
            rois = crop_rois(enhanced, res)[:8]
            cols = st.columns(min(4, max(1, len(rois))))
            for i, (d, roi) in enumerate(rois):
                cols[i % len(cols)].image(roi, caption=f"{d.cls_name.split()[0]} {d.score:.2f}")
        else:
            st.info("Không có tổn thương nào vượt ngưỡng hiển thị. Thử hạ ngưỡng ở thanh bên.")
        buf = io.BytesIO()
        Image.fromarray(overlay).save(buf, format="PNG")
        st.download_button(
            "🖼️ Tải ảnh kết quả đang xem (PNG)",
            buf.getvalue(),
            f"ketqua_{batch.safe_name(patient_code)}_{batch.safe_name(by_fid[pick]['name'].rsplit('.', 1)[0])}.png",
            "image/png",
        )

    # ---- xuất báo cáo tổng hợp ----
    st.subheader("📤 Xuất báo cáo tổng hợp")
    patient = {"code": patient_code}
    info = batch.make_info(profile, PROFILES[profile]["label"], conf, priority_high, [CLASS_LIST[i] for i in classes])
    base = f"baocao_{batch.safe_name(patient_code)}_{info['created_at'][:10]}"
    if summ["n_ok"] < len(items):
        st.caption(f"Báo cáo gồm {len(entries)}/{len(items)} ảnh đã có kết quả với cài đặt hiện tại.")
    st.caption("Báo cáo xuất ra không kèm họ tên và tuổi; chỉ có mã bệnh nhân.")
    x1, x2, x3, x4, x5 = st.columns(5)
    x1.download_button(
        "📄 Báo cáo (HTML)",
        batch.build_html(entries, patient, info),
        f"{base}.html",
        "text/html",
        help="Mở bằng trình duyệt; in (Ctrl+P) → Lưu thành PDF nếu cần.",
    )
    x2.download_button(
        "📦 Gói đầy đủ (ZIP)",
        batch.build_zip(entries, patient, info),
        f"{base}.zip",
        "application/zip",
        help="HTML + JSON + 2 file CSV + ảnh kết quả đã vẽ khung.",
    )
    x3.download_button("📊 Tổng hợp (CSV)", batch.build_summary_csv(entries), f"{base}_tonghop.csv", "text/csv")
    x4.download_button("🔬 Tổn thương (CSV)", batch.build_detections_csv(entries), f"{base}_tonthuong.csv", "text/csv")
    x5.download_button("{ } Báo cáo (JSON)", batch.build_json(entries, patient, info), f"{base}.json", "application/json")

    # ---- lưu 1 Ca khám (Study) vào Hàng đợi ưu tiên ----
    st.subheader("💾 Lưu Ca khám vào Hàng đợi ưu tiên")
    st.caption(
        "Gom toàn bộ các phim của lượt chụp này thành **1 Ca khám (Study)** trong data/mammo.db "
        "ở trạng thái **Chờ đọc**, kèm cả ảnh gốc (để bác sĩ bật/tắt box và dùng CLAHE khi hội chẩn)."
    )
    existing_db_hashes = db.study_existing_hashes(patient_code) if patient_code else set()
    unsaved = [
        e
        for e in ok_entries
        if patient_code not in store[e["fid"]]["saved"] and hash_of[e["fid"]] not in existing_db_hashes
    ]
    open_studies = [
        s
        for s in db.list_studies(statuses=["Chờ đọc", "Đang đọc"], search=patient_code)
        if s["study_code"] == patient_code
    ] if patient_code else []

    with st.form("save_study_form"):
        target_study_id = None
        if open_studies:
            opts = [None] + [s["id"] for s in open_studies]
            fmt = lambda sid: (
                "➕ Tạo Ca khám mới"
                if sid is None
                else f"📎 Bổ sung vào Ca đang chờ #{sid} ({next(x['n_images'] for x in open_studies if x['id'] == sid)} phim)"
            )
            target_study_id = st.selectbox("Cách lưu", opts, format_func=fmt)
        auto_on = st.checkbox("Tự động tạo ghi chú tóm tắt cho từng phim", value=True)
        note = st.text_area("Ghi chú lâm sàng / chỉ định cho ca khám", height=70)
        if unsaved and auto_on:
            st.caption("Tóm tắt sẽ lưu:")
            for e in unsaved:
                vtag = f"[{e['view']}] " if e.get("view") else ""
                st.caption(f"• {vtag}{e['name']}: {batch.auto_note(e['report'])}")
        go = st.form_submit_button(
            f"💾 Lưu Ca khám ({len(unsaved)} phim mới)",
            type="primary",
            disabled=not unsaved,
        )
    if go:
        if not patient_code:
            st.error("Cần nhập Mã bệnh nhân trước khi lưu.")
        else:
            save_items = []
            for e in unsaved:
                it = store[e["fid"]]
                img_note = batch.auto_note(e["report"]) if auto_on else ""
                save_items.append(
                    {
                        "report": e["report"],
                        "overlay_jpg": it["overlay_jpg"],
                        "orig_jpg": it.get("orig_jpg", b""),
                        "view_pos": e.get("view", ""),
                        "image_hash": hash_of[e["fid"]],
                        "note": img_note,
                    }
                )
            sid, n_added, n_skip = db.save_study(
                patient_code,
                patient_name=patient_name,
                age=age,
                note=note,
                items=save_items,
                study_id=target_study_id,
                created_by=current_user,
            )
            for e in unsaved:
                store[e["fid"]]["saved"][patient_code] = sid
            st.success(
                f"Đã lưu Ca khám **#{sid}** (Mã BN `{patient_code}`, thêm {n_added} phim"
                + (f", bỏ qua {n_skip} phim trùng" if n_skip else "")
                + "). Xem ở trang **📋 Hàng đợi ưu tiên**."
            )
    elif not unsaved:
        st.caption("Tất cả phim của mã bệnh nhân này đã được lưu trong DB.")


# ------------------------- Trang chủ -------------------------
if page == "🏠 Trang chủ":
    st.title("🩻 Mammo AI Triage")
    st.warning(
        "⚠️ **Cảnh báo:** đây là công cụ nghiên cứu, chỉ hỗ trợ tham khảo và **không dùng để chẩn đoán**. "
        "Mô hình có thể bỏ sót tổn thương hoặc báo động giả; mọi kết quả phải được bác sĩ chuyên khoa xem xét. "
        "Không nhập họ tên thật nếu app chạy công khai."
    )
    st.subheader("Quy trình sử dụng")
    st.markdown(
        "1. Vào **🔬 Phân tích ca khám** ở thanh bên.\n"
        "2. Nhập **Mã bệnh nhân / Mã ca** (bắt buộc), tải bộ phim của ca (chuẩn 4 thế chụp **L-CC, L-MLO, R-CC, R-MLO**) và gán thế chụp.\n"
        "3. Hệ thống tự động phân tích từng phim, tổng hợp mức ưu tiên chung của cả ca và cho phép soi đối xứng 4 phim với công cụ **CLAHE / Đảo màu / Ẩn-hiện Box**.\n"
        "4. Bấm **Lưu Ca khám** để đẩy ca vào **📋 Hàng đợi ưu tiên** (mặc định xếp **Chờ đọc & CAO lên đầu**).\n"
        "5. Tại **📋 Hàng đợi ưu tiên**, bác sĩ soi phim chi tiết, cập nhật kết luận và đánh dấu **Đã đọc**."
    )
    st.subheader("Mức ưu tiên (theo ngưỡng đang chọn ở thanh bên)")
    st.markdown(
        f"- 🔴 **CAO**: điểm cao nhất ≥ {priority_high:.2f}\n"
        f"- 🟠 **TRUNG BÌNH**: ≥ {conf:.2f} nhưng < {priority_high:.2f}\n"
        f"- 🟢 **THƯỜNG**: không có phát hiện nào ≥ {conf:.2f}\n\n"
        "Mức ưu tiên chung của **Ca khám (Study)** bằng mức cao nhất trong các phim của ca."
    )

elif page == "🔬 Phân tích ca khám":
    page_analysis()

# ------------------------- Trang Hàng đợi ưu tiên (Study Triage Queue) -------------------------
else:
    st.title("📋 Hàng đợi ưu tiên bác sĩ")
    all_studies = db.list_studies(order="triage")
    unread_cao = sum(r["priority"] == "CAO" and r["triage_status"] != "Đã đọc" for r in all_studies)
    unread_tb = sum(r["priority"] == "TRUNG BÌNH" and r["triage_status"] != "Đã đọc" for r in all_studies)
    n_wait = sum(r["triage_status"] == "Chờ đọc" for r in all_studies)
    n_done = sum(r["triage_status"] == "Đã đọc" for r in all_studies)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Tổng số ca khám", len(all_studies))
    m2.metric("⏳ Chờ đọc", n_wait)
    m3.metric("🔴 CAO (chưa đọc)", unread_cao)
    m4.metric("🟠 TB (chưa đọc)", unread_tb)
    m5.metric("✅ Đã đọc", n_done)

    if not all_studies:
        st.info("Chưa có ca khám nào. Hãy phân tích ở trang **🔬 Phân tích ca khám** rồi bấm **Lưu Ca khám**.")
        st.stop()

    f1, f2, f3 = st.columns([2, 1.5, 1.5])
    search = f1.text_input("🔎 Tìm theo mã bệnh nhân, họ tên, tên ảnh, ghi chú")
    pri = f2.multiselect("Mức ưu tiên", ["CAO", "TRUNG BÌNH", "THƯỜNG"], default=["CAO", "TRUNG BÌNH", "THƯỜNG"])
    stt_filter = f3.multiselect("Trạng thái đọc", list(db.TRIAGE_STATUSES), default=list(db.TRIAGE_STATUSES))
    order = st.radio(
        "Sắp xếp hàng đợi",
        list(db.STUDY_ORDERS),
        index=0,
        format_func=db.STUDY_ORDERS.get,
        horizontal=True,
        key="study_order",
        help="Mặc định: Hàng đợi ưu tiên đưa các ca Chờ đọc/Đang đọc có mức ưu tiên CAO lên đầu.",
    )
    rows = db.list_studies(pri, stt_filter, search, order=order)
    st.caption(f"{len(rows)} ca khám (đang xếp theo: {db.STUDY_ORDERS[order].lower()}).")

    if rows:
        df_all = pd.DataFrame(rows).rename(
            columns={
                "id": "ID",
                "triage_status": "Trạng thái",
                "priority": "Ưu tiên",
                "study_code": "Mã bệnh nhân",
                "patient_name": "Họ tên",
                "age": "Tuổi",
                "n_images": "Số phim",
                "views_text": "Thế chụp",
                "n_det": "Tổn thương",
                "top_score": "Điểm cao nhất",
                "profile": "Mô hình",
                "exam_time": "Thời gian khám",
                "reviewed_by": "Bác sĩ đọc",
                "note": "Ghi chú",
            }
        )
        cols_keep = [
            "ID", "Trạng thái", "Ưu tiên", "Mã bệnh nhân", "Họ tên", "Tuổi",
            "Số phim", "Thế chụp", "Tổn thương", "Điểm cao nhất", "Mô hình", "Thời gian khám", "Bác sĩ đọc", "Ghi chú",
        ]
        df_all = df_all[cols_keep]
        st.caption("🟢 Thường · 🟠 Trung bình · 🔴 Cao  |  Mặc định đẩy các ca chưa đọc mức CAO lên đầu hàng đợi")
        df_show = df_all.copy()
        df_show["Ưu tiên"] = df_show["Ưu tiên"].map(lambda p: f"{PRIORITY_STYLE.get(p, ('',))[0]} {p}")
        df_show["Trạng thái"] = df_show["Trạng thái"].map(lambda s: STATUS_BADGE.get(s, s))
        st.dataframe(style_priority(df_show, df_all["Ưu tiên"]), hide_index=True)
        st.download_button(
            "⬇️ Xuất hàng đợi ca khám (CSV)",
            batch.dataframe_to_csv_bytes(df_all),
            "hang_doi_ca_kham.csv",
            "text/csv",
        )

        # ---- Chi tiết Ca khám ----
        st.subheader("🩻 Chi tiết & Soi Ca khám")
        label = {
            r["id"]: (
                f"{PRIORITY_STYLE[r['priority']][0]} #{r['id']} · {STATUS_BADGE.get(r['triage_status'], r['triage_status'])} · "
                f"BN {r['study_code']} ({r['patient_name'] or '—'}) · {r['n_images']} phim · "
                f"điểm {r['top_score']:.2f} · {r['exam_time']}"
            )
            for r in rows
        }
        pick = st.selectbox("Chọn Ca khám để đọc phim", list(label), format_func=label.get)
        study = db.get_study(pick)
        if study:
            # Thanh trạng thái đọc phim nhanh
            s1, s2, s3, s4 = st.columns([3, 1.2, 1.2, 1.2])
            icon, kind = PRIORITY_STYLE.get(study["priority"], ("", "info"))
            rev_info = (
                f" · Đọc bởi `{study['reviewed_by']}` lúc {study['reviewed_at']}"
                if study.get("reviewed_at")
                else ""
            )
            getattr(s1, kind)(
                f"{icon} **{study['priority']}** · {STATUS_BADGE.get(study['triage_status'], study['triage_status'])} · "
                f"{study['n_images']} phim · {study['n_det']} tổn thương · max {study['top_score']:.2f}{rev_info}"
            )
            if s2.button("⏳ Chờ đọc", use_container_width=True, disabled=study["triage_status"] == "Chờ đọc"):
                db.set_study_status(pick, "Chờ đọc", current_user)
                st.rerun()
            if s3.button("👁️ Đang đọc", use_container_width=True, disabled=study["triage_status"] == "Đang đọc"):
                db.set_study_status(pick, "Đang đọc", current_user)
                st.rerun()
            if s4.button("✅ Đã đọc", type="primary", use_container_width=True, disabled=study["triage_status"] == "Đã đọc"):
                db.set_study_status(pick, "Đã đọc", current_user)
                st.rerun()

            imgs = study["images"]
            if imgs:
                show_boxes, use_clahe, clahe_clip, invert = _viewer_controls(f"study_{pick}")
                missing_orig = any(not im.get("orig_jpg") for im in imgs)
                if missing_orig and not show_boxes:
                    st.caption("ℹ️ Ca cũ chỉ lưu ảnh có khung vẽ sẵn nên không ẩn được box cũ; CLAHE và Đảo màu vẫn áp dụng bình thường.")

                tab_grid, tab_detail = st.tabs(["🩻 Lưới phim (4 thế chụp)", "🔍 Soi chi tiết từng phim & ROI"])
                with tab_grid:
                    by_std = {}
                    extras = []
                    for im in imgs:
                        vp = im.get("view_pos") or ""
                        if vp in STD_VIEWS and vp not in by_std:
                            by_std[vp] = im
                        else:
                            extras.append(im)
                    if len(by_std) >= 2:
                        st.caption("Bố cục chuẩn X-quang vú: Phải (R) bên trái màn hình · Trái (L) bên phải màn hình.")
                        for row_views in (("R-CC", "L-CC"), ("R-MLO", "L-MLO")):
                            c_r, c_l = st.columns(2)
                            for col_ui, vp in zip((c_r, c_l), row_views):
                                im = by_std.get(vp)
                                if not im:
                                    col_ui.info(f"**{vp}** — chưa có phim")
                                    continue
                                _enh, vis, _has_o = _render_saved_film(im, show_boxes, use_clahe, clahe_clip, invert)
                                if vis is not None:
                                    col_ui.image(
                                        vis,
                                        caption=f"{vp} · {PRIORITY_STYLE[im['priority']][0]} {im['priority']} ({im['top_score']:.2f}, {im['n_det']} tổn thương)",
                                    )
                    else:
                        extras = imgs

                    if extras:
                        limit_n = 8
                        show_list_im = extras[:limit_n]
                        if len(extras) > limit_n:
                            st.caption(f"Hiển thị {limit_n}/{len(extras)} phim chưa gán thế chụp chuẩn (chọn từng phim ở tab Soi chi tiết).")
                        gcols = st.columns(min(4, max(1, len(show_list_im))))
                        for idx, im in enumerate(show_list_im):
                            _enh, vis, _has_o = _render_saved_film(im, show_boxes, use_clahe, clahe_clip, invert)
                            if vis is not None:
                                vp_lbl = f"[{im['view_pos']}] " if im.get("view_pos") else ""
                                gcols[idx % len(gcols)].image(
                                    vis,
                                    caption=f"{vp_lbl}{im['image_name']} · {PRIORITY_STYLE[im['priority']][0]} {im['top_score']:.2f}",
                                )

                with tab_detail:
                    flabel = {
                        im["id"]: (
                            (f"[{im['view_pos']}] " if im.get("view_pos") else "")
                            + f"{im['image_name']} · {PRIORITY_STYLE[im['priority']][0]} {im['priority']} ({im['top_score']:.2f})"
                        )
                        for im in imgs
                    }
                    fpick = st.selectbox("Chọn phim trong ca", list(flabel), format_func=flabel.get, key=f"fp_{pick}")
                    film = next(im for im in imgs if im["id"] == fpick)
                    enh_f, vis_f, has_o = _render_saved_film(film, show_boxes, use_clahe, clahe_clip, invert)
                    ca, cb = st.columns([1.3, 1])
                    if vis_f is not None:
                        ca.image(vis_f, caption=f"{film['image_name']} ({film['width']}×{film['height']} · {film['profile']})")
                    cb.markdown(
                        f"**Thế chụp:** `{film.get('view_pos') or 'Chưa gán'}` · **Ngưỡng:** `{film['conf']}` · "
                        f"**Tổn thương:** `{film['n_det']}`"
                    )
                    if film["detections"]:
                        cb.dataframe(
                            pd.DataFrame(
                                [
                                    {"Lớp": d["class"], "Điểm": d["score"], "Box (x1,y1,x2,y2)": str(d["box_xyxy"])}
                                    for d in film["detections"]
                                ]
                            ),
                            hide_index=True,
                        )
                        if enh_f is not None:
                            orig_wh = (int(film["width"]), int(film["height"])) if film.get("width") and film.get("height") else None
                            rois = crop_roi_dicts(enh_f, film["detections"], orig_size=orig_wh)[:6]
                            if rois:
                                cb.markdown("**ROI** *(theo CLAHE/Âm bản đang chọn)*")
                                rcols = cb.columns(min(3, len(rois)))
                                for ri, (d, roi) in enumerate(rois):
                                    rcols[ri % len(rcols)].image(roi, caption=f"{d['class'].split()[0]} {d['score']:.2f}")
                    else:
                        cb.info("Phim này không có tổn thương vượt ngưỡng.")

                    # Sửa thế chụp hoặc xóa 1 phim
                    vp_opts = ["", *VIEWS]
                    cur_vp = film.get("view_pos") or ""
                    new_vp = cb.selectbox(
                        "Đổi thế chụp của phim này",
                        vp_opts,
                        index=vp_opts.index(cur_vp) if cur_vp in vp_opts else 0,
                        format_func=lambda v: "— Chưa gán —" if v == "" else v,
                        key=f"edit_vp_{fpick}",
                    )
                    vb1, vb2 = cb.columns(2)
                    if vb1.button("Lưu thế chụp", key=f"save_vp_{fpick}"):
                        db.update_case_view(fpick, new_vp)
                        st.rerun()
                    if vb2.button("🗑️ Xóa phim này", key=f"del_film_{fpick}"):
                        db.delete_case(fpick)
                        st.rerun()

            with st.expander("✏️ Cập nhật thông tin & Kết luận Ca khám", expanded=False):
                with st.form(f"edit_study_{pick}"):
                    ec1, ec2, ec3 = st.columns([2, 2, 1])
                    ec = ec1.text_input("Mã bệnh nhân", study["study_code"] or "")
                    en = ec2.text_input("Họ tên", study["patient_name"] or "")
                    ea = ec3.number_input("Tuổi", min_value=0, max_value=120, value=study["age"], step=1, placeholder="—")
                    est = st.selectbox(
                        "Trạng thái đọc",
                        list(db.TRIAGE_STATUSES),
                        index=list(db.TRIAGE_STATUSES).index(study["triage_status"])
                        if study["triage_status"] in db.TRIAGE_STATUSES
                        else 0,
                    )
                    eno = st.text_area("Kết luận / Ghi chú bác sĩ", study["note"] or "", height=80)
                    if st.form_submit_button("💾 Cập nhật Ca khám"):
                        if not ec.strip():
                            st.error("Mã bệnh nhân không được để trống.")
                        else:
                            db.update_study(
                                pick,
                                ec,
                                en,
                                int(ea) if ea is not None else None,
                                eno,
                                triage_status=est,
                                reviewed_by=current_user,
                            )
                            st.success("Đã cập nhật.")
                            st.rerun()

                confirm = st.checkbox("Tôi muốn xóa toàn bộ Ca khám này (gồm tất cả các phim)", key=f"cf_s_{pick}")
                if st.button("🗑️ Xóa Ca khám", disabled=not confirm):
                    db.delete_study(pick)
                    st.rerun()

    with st.expander("⚠️ Xóa toàn bộ danh sách"):
        ok = st.checkbox("Tôi hiểu thao tác này không thể hoàn tác")
        if st.button("Xóa tất cả", disabled=not ok):
            db.delete_all()
            st.rerun()
