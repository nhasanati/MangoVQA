"""
MangoVQA — aplikasi utama (Streamlit), versi dengan tiga sumber masukan dan
tampilan masker HSV.

Dibangun di atas app_vqa_i18n.py (antarmuka dwibahasa) dengan tiga tambahan:
  1. Modul masukan (InputAcquirer) menerima tiga sumber: berkas citra, tangkapan
     kamera (webcam/kamera HP), atau satu frame yang dipilih dari berkas video.
     Apa pun sumbernya, masukan diubah menjadi SATU citra BGR sebelum T1, jadi
     engine tidak berubah sama sekali.
  2. Tampilan masker HSV per objek, yaitu piksel yang benar-benar dipakai
     color.py untuk menentukan warna:
       * buah non-Reject : piksel buah (S>=40, 40<=V<=250) dasar median hue;
       * buah Reject     : piksel cacat per sub-kategori (hitam/abu/coklat).
     Masker dihitung ulang dengan ambang yang SAMA dari color.py (konstanta
     diimpor, bukan disalin), hanya untuk ditampilkan; tidak mengubah jawaban.
  3. Hamparan deteksi + jejak penalaran tetap seperti app_vqa_i18n.py.

app_vqa.py, app_vqa_i18n.py, dan main.py lama di akar repo tidak disentuh.

Jalankan:
    cd C:\\Users\\Lenovo\\Mango-YOLO
    streamlit run vqa/main.py
"""
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vqa_engine as E          # noqa: E402
import config as C              # noqa: E402
import color as CL              # noqa: E402
from app_vqa_i18n import UI as BASE_UI, show_answer   # noqa: E402

# ---------------------------------------------------------------------------
# Teks antarmuka tambahan (digabung ke kamus app_vqa_i18n).
# ---------------------------------------------------------------------------
EXTRA_UI = {
    "id": {
        "source_label": "Sumber masukan",
        "src_image": "🖼️ Berkas citra",
        "src_camera": "📷 Kamera",
        "src_video": "🎞️ Berkas video",
        "camera": "Ambil foto mangga dengan kamera",
        "camera_note": "Kamera berbeda dari kondisi foto data latih (pencahayaan, "
                       "latar, jarak), jadi hasil deteksi bisa kurang akurat.",
        "video": "Unggah video mangga",
        "video_fail": "Video gagal dibuka. Coba format mp4/avi lain.",
        "frame_label": "Pilih frame yang dianalisis",
        "frame_info": "frame {i} dari {n} · detik ke-{t:.1f}",
        "await_camera": "Ambil foto untuk mulai bertanya.",
        "await_video": "Unggah video untuk mulai bertanya.",
        "cap_input_cam": "Tangkapan kamera",
        "cap_input_vid": "Frame video terpilih",
        "mask_title": "🎨 Masker HSV per objek",
        "mask_caption": "Area yang dianalisis = bagian tengah kotak (tepi dipangkas "
                        "{s:.0%}). Piksel gelap = dibuang (latar/bayangan/sorotan).",
        "mask_crop": "Potongan kotak",
        "mask_view": "Masker HSV",
        "mask_fruit": "Piksel buah terpakai: {p:.0%} · median hue: {h} · warna: {c}",
        "mask_relaxed": " (masker dilonggarkan: piksel bersaturasi cukup < 20)",
        "mask_reject": "Sehat: {h:.0%} · cacat: {d:.0%} "
                       "(hitam {k:.0%}, abu {a:.0%}, coklat {b:.0%}) · warna: {c}",
        "legend": "Legenda Reject: 🟪 hitam/gelap · 🟦 abu-abu · 🟥 coklat · "
                  "piksel asli = sehat",
    },
    "en": {
        "source_label": "Input source",
        "src_image": "🖼️ Image file",
        "src_camera": "📷 Camera",
        "src_video": "🎞️ Video file",
        "camera": "Take a photo of the mangoes",
        "camera_note": "Camera conditions differ from the training photos (lighting, "
                       "background, distance), so detection may be less accurate.",
        "video": "Upload a mango video",
        "video_fail": "The video could not be opened. Try another mp4/avi file.",
        "frame_label": "Select the frame to analyse",
        "frame_info": "frame {i} of {n} · at {t:.1f} s",
        "await_camera": "Take a photo to start asking questions.",
        "await_video": "Upload a video to start asking questions.",
        "cap_input_cam": "Camera capture",
        "cap_input_vid": "Selected video frame",
        "mask_title": "🎨 HSV mask per object",
        "mask_caption": "Analysed area = centre of the box ({s:.0%} trimmed from each "
                        "edge). Dark pixels = discarded (background/shadow/highlight).",
        "mask_crop": "Box crop",
        "mask_view": "HSV mask",
        "mask_fruit": "Fruit pixels used: {p:.0%} · median hue: {h} · colour: {c}",
        "mask_relaxed": " (relaxed mask: fewer than 20 saturated pixels)",
        "mask_reject": "Healthy: {h:.0%} · defect: {d:.0%} "
                       "(black {k:.0%}, grey {a:.0%}, brown {b:.0%}) · colour: {c}",
        "legend": "Reject legend: 🟪 black/dark · 🟦 grey · 🟥 brown · "
                  "original pixels = healthy",
    },
}
UI = {lang: {**BASE_UI[lang], **EXTRA_UI[lang]} for lang in BASE_UI}

VIDEO_TYPES = ["mp4", "avi", "mov", "mkv"]

# Warna sorotan cacat (BGR)
DEFECT_COLOR = {"hitam": (255, 0, 255), "abu": (255, 255, 0), "coklat": (0, 0, 255)}
DIM = 0.25           # faktor peredup piksel yang dibuang masker


# ---------------------------------------------------------------------------
# InputAcquirer — semua sumber -> satu citra BGR
# ---------------------------------------------------------------------------
def decode_image(data: bytes):
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


def video_path(st, up):
    """Simpan video unggahan ke berkas sementara sekali saja per unggahan."""
    key = f"video_{up.file_id}"
    if key not in st.session_state:
        suffix = os.path.splitext(up.name)[1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(up.getvalue())
        st.session_state[key] = f.name
    return st.session_state[key]


def video_info(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return 0, 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    cap.release()
    return n, fps


def read_frame(path, idx):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def acquire_input(st, T):
    """Kembalikan (img_bgr, caption) atau (None, None) bila belum ada masukan."""
    st.markdown(f"**{T['source_label']}**")
    src = st.radio("source", ["image", "camera", "video"], key="source",
                   horizontal=True, label_visibility="collapsed",
                   format_func=lambda s: T[f"src_{s}"])

    if src == "image":
        st.markdown(f"**{T['uploader']}**")
        up = st.file_uploader("uploader", type=["jpg", "jpeg", "png"], key="uploader",
                              label_visibility="collapsed")
        if up is None:
            st.info(T["await_upload"])
            return None, None
        return decode_image(up.getvalue()), T["cap_input"]

    if src == "camera":
        st.markdown(f"**{T['camera']}**")
        shot = st.camera_input("camera", key="camera", label_visibility="collapsed")
        st.caption(T["camera_note"])
        if shot is None:
            st.info(T["await_camera"])
            return None, None
        return decode_image(shot.getvalue()), T["cap_input_cam"]

    st.markdown(f"**{T['video']}**")
    up = st.file_uploader("video", type=VIDEO_TYPES, key="video",
                          label_visibility="collapsed")
    if up is None:
        st.info(T["await_video"])
        return None, None
    path = video_path(st, up)
    n, fps = video_info(path)
    if n <= 0:
        st.error(T["video_fail"])
        return None, None
    st.markdown(f"**{T['frame_label']}**")
    idx = st.slider("frame", 0, n - 1, 0, key=f"frame_{up.file_id}",
                    label_visibility="collapsed")
    st.caption(T["frame_info"].format(i=idx + 1, n=n, t=idx / fps if fps else 0.0))
    frame = read_frame(path, idx)
    if frame is None:
        st.error(T["video_fail"])
        return None, None
    return frame, T["cap_input_vid"]


# ---------------------------------------------------------------------------
# Masker HSV — ambang identik dengan color.py (konstanta diimpor)
# ---------------------------------------------------------------------------
def hsv_mask_view(img_bgr, box, lang, T):
    """Kembalikan (crop_bgr, mask_vis_bgr, teks_statistik) untuk satu objek."""
    crop = CL.crop_bbox(img_bgr, box["bbox"])
    if crop.size == 0:
        return None, None, ""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    H, S, V = (hsv[..., i].astype(int) for i in range(3))
    color_txt = ", ".join(CL.color_name(c, lang) for c in box.get("color_list", []))

    if box["cls"] == C.REJECT_ID:
        # sama dengan CL.reject_color_analysis
        fruit = (V >= CL.VAL_MIN) & (V <= CL.VAL_MAX)
        n = max(int(fruit.sum()), 1)
        dark = (V < CL.DEFECT_VAL_DARK) & fruit
        pale = (S < CL.DEFECT_SAT_PALE) & (V >= CL.DEFECT_VAL_DARK) & fruit
        brown = ((H <= 25) & (S >= CL.DEFECT_SAT_PALE) & (V >= CL.DEFECT_VAL_DARK)
                 & (V < 170) & fruit)
        defect = dark | pale | brown
        vis = crop.copy()
        vis[~fruit] = (vis[~fruit] * DIM).astype(np.uint8)
        for m, cid in ((dark, "hitam"), (pale, "abu"), (brown, "coklat")):
            vis[m] = (0.4 * vis[m] + 0.6 * np.array(DEFECT_COLOR[cid])).astype(np.uint8)
        stats = T["mask_reject"].format(
            h=(fruit & ~defect).sum() / n, d=defect.sum() / n, k=dark.sum() / n,
            a=pale.sum() / n, b=brown.sum() / n, c=color_txt)
        return crop, vis, stats

    # sama dengan CL.fruit_hue_pixels
    mask = (S >= CL.SAT_MIN) & (V >= CL.VAL_MIN) & (V <= CL.VAL_MAX)
    relaxed = mask.sum() < 20
    if relaxed:
        mask = (V >= CL.VAL_MIN) & (V <= CL.VAL_MAX)
    vis = crop.copy()
    vis[~mask] = (vis[~mask] * DIM).astype(np.uint8)
    hue = f"{np.median(H[mask]):.0f}" if mask.any() else "-"
    stats = T["mask_fruit"].format(p=mask.sum() / mask.size, h=hue, c=color_txt)
    if relaxed:
        stats += T["mask_relaxed"]
    return crop, vis, stats


def show_masks(st, img_bgr, analysis, T):
    with st.expander(T["mask_title"], expanded=True):
        st.caption(T["mask_caption"].format(s=CL.BBOX_SHRINK))
        if any(b["cls"] == C.REJECT_ID for b in analysis.boxes):
            st.caption(T["legend"])
        for b in analysis.boxes:
            crop, vis, stats = hsv_mask_view(img_bgr, b, analysis.lang, T)
            if crop is None:
                continue
            st.markdown(f"**{b['obj']} · {C.GRADE_LABEL[analysis.lang][b['cls']]}**")
            c1, c2 = st.columns(2)
            with c1:
                st.image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), caption=T["mask_crop"],
                         use_container_width=True)
            with c2:
                st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), caption=T["mask_view"],
                         use_container_width=True)
            st.caption(stats)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def run_ui():
    import streamlit as st

    default_lang = os.environ.get("MANGOVQA_LANG", "id").lower()
    if default_lang not in UI:
        default_lang = "id"
    lang = st.session_state.get("lang", default_lang)
    T = UI[lang]

    st.set_page_config(page_title=T["page_title"], layout="centered")
    st.title(T["title"])

    @st.cache_resource
    def load_engine():
        return E.MangoVQAEngine()

    # Label widget dibuat TETAP & disembunyikan (lihat app_vqa_i18n.py).
    st.sidebar.header(T["sidebar_header"])
    st.sidebar.markdown(f"**{T['lang_label']}**", help=T["lang_help"])
    lang = st.sidebar.radio(
        "lang", ["id", "en"], key="lang", label_visibility="collapsed",
        format_func=lambda x: "Indonesia" if x == "id" else "English")
    T = UI[lang]

    st.sidebar.markdown(f"**{T['conf_label']}**", help=T["conf_help"])
    conf = st.sidebar.slider("conf", 0.05, 0.90, 0.30, 0.05, key="conf",
                             label_visibility="collapsed")

    engine = load_engine()

    # ---- Modul masukan ----
    img_bgr, cap_input = acquire_input(st, T)
    if img_bgr is None:
        if cap_input is not None:
            st.error(T["read_fail"])
        return

    # ---- Tahap T1+T2 ----
    analysis = engine.analyze(img_bgr, lang=lang, conf=conf)

    c1, c2 = st.columns(2)
    with c1:
        st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption=cap_input,
                 use_container_width=True)
    with c2:
        st.image(cv2.cvtColor(analysis.plot_bgr, cv2.COLOR_BGR2RGB),
                 caption=T["cap_detect"], use_container_width=True)

    if not analysis.boxes:
        st.warning(T["no_object"])
        return

    summ = analysis.detection_summary()
    st.subheader(T["summary"])
    st.write(f"**{T['total']}: {summ['total']}**")
    st.write(" · ".join(f"{g}: {n}" for g, n in summ["per_grade"].items()))

    show_masks(st, img_bgr, analysis, T)

    st.divider()

    # ---- Tahap T3: dua jalur ----
    tab_open, tab_tpl = st.tabs([T["tab_open"], T["tab_tpl"]])

    with tab_open:
        st.caption(T["open_caption"])
        q = st.text_input(T["q_label"], placeholder=T["q_placeholder"])
        if q.strip():
            show_answer(st, engine.ask_open(analysis, q), T)
        with st.expander(T["examples_title"]):
            st.markdown(T["examples"])

    with tab_tpl:
        def qlabel(i):
            s = analysis.answer_bank[i]
            tag = "🌐" if s["level"] == "global" else f"📍{s['object_id']}"
            multi = T["multi"] if s["answer_type"] == "multi_label" else ""
            return f"{tag}  {s['question']}{multi}"

        idx = st.selectbox(T["select_label"], range(len(analysis.answer_bank)),
                           format_func=qlabel)
        show_answer(st, engine.ask_template(analysis, idx), T)

    with st.expander(T["all_qa"]):
        for s in analysis.answer_bank:
            tag = "🌐" if s["level"] == "global" else f"📍{s['object_id']}"
            st.markdown(f"- {tag} {s['question']} → **{', '.join(s['answers'])}**")


if __name__ == "__main__":
    run_ui()
