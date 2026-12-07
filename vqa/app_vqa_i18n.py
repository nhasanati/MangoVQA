"""
MangoVQA — Antarmuka Tanya-Jawab Mutu Mangga (Streamlit), versi dwibahasa.

Sama persis dengan app_vqa.py, kecuali SELURUH teks antarmuka ikut berpindah
bahasa mengikuti pilihan di sidebar (bukan hanya pertanyaan dan jawabannya).

Berkas ini sengaja dipisah dari app_vqa.py agar aplikasi asli tidak tersentuh.
Tidak ada modul lain yang mengimpornya, sehingga tidak ada pengaruh apa pun
terhadap vqa_engine.py, generate_vqa.py, maupun eval_vqa.py.

Jalankan:
    cd C:\\Users\\Lenovo\\Mango-YOLO
    streamlit run vqa/app_vqa_i18n.py
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vqa_engine as E   # noqa: E402

# ---------------------------------------------------------------------------
# Kamus teks antarmuka. Kunci sama dengan kode bahasa yang dipakai engine.
# Menambah bahasa ketiga cukup menambah satu entri di sini.
# ---------------------------------------------------------------------------
UI = {
    "id": {
        "page_title": "MangoVQA — Tanya Jawab Mutu Mangga",
        "title": "🥭 MangoVQA — Tanya Jawab Mutu Mangga",
        "sidebar_header": "⚙️ Pengaturan",
        "lang_label": "Bahasa",
        "lang_help": "Mengubah bahasa pertanyaan, jawaban, dan seluruh antarmuka.",
        "conf_label": "Confidence (conf)",
        "conf_help": "Bawaan 0,30; dipilih untuk menjaga recall kelas Reject "
                     "yang jumlah datanya sedikit.",
        "uploader": "Unggah gambar mangga",
        "await_upload": "Silakan unggah gambar untuk mulai bertanya.",
        "read_fail": "Gambar gagal dibaca. Coba unggah ulang.",
        "cap_input": "Gambar diunggah",
        "cap_detect": "Hasil deteksi",
        "no_object": "Tidak ada mangga terdeteksi. Turunkan Confidence di sidebar.",
        "summary": "Ringkasan deteksi",
        "total": "Total mangga terdeteksi",
        "tab_open": "✍️ Ketik pertanyaan (terbuka)",
        "tab_tpl": "📋 Pilih dari daftar (templat)",
        "open_caption": "Ketik pertanyaan bebas; sistem memetakannya ke tipe "
                        "pertanyaan terdekat.",
        "q_label": "Pertanyaan",
        "q_placeholder": "mis. berapa mangga class 1? / warna apa saja?",
        "examples_title": "Contoh pertanyaan yang dikenali",
        "examples": (
            "- berapa jumlah mangga? · berapa mangga class 2? · apakah ada reject?\n"
            "- grade apa saja? · warna apa saja? · berapa mangga kuning?\n"
            "- grade paling banyak? · mutu tertinggi? · apakah semua layak jual?\n"
            "- grade di sisi kiri? · apa warna mangga ini? · apa grade obj_2?"),
        "select_label": "Pilih pertanyaan",
        "answer": "Jawaban",
        "meta": "pertanyaan: “{q}” · tipe: {t} · level: {l} · "
                "jenis jawaban: {a} · jalur: {r}",
        "trace": "🔎 Jejak penalaran (langkah algoritma)",
        "all_qa": "📋 Lihat semua pertanyaan & jawaban untuk gambar ini",
        "multi": " (multi)",
    },
    "en": {
        "page_title": "MangoVQA — Mango Quality Question Answering",
        "title": "🥭 MangoVQA — Mango Quality Question Answering",
        "sidebar_header": "⚙️ Settings",
        "lang_label": "Language",
        "lang_help": "Changes the question and answer language and the whole interface.",
        "conf_label": "Confidence (conf)",
        "conf_help": "Default 0.30; chosen to preserve recall on the under-represented "
                     "Reject class.",
        "uploader": "Upload a mango image",
        "await_upload": "Upload an image to start asking questions.",
        "read_fail": "The image could not be read. Please upload it again.",
        "cap_input": "Uploaded image",
        "cap_detect": "Detection result",
        "no_object": "No mango detected. Lower the Confidence value in the sidebar.",
        "summary": "Detection summary",
        "total": "Mangoes detected",
        "tab_open": "✍️ Type a question (free text)",
        "tab_tpl": "📋 Pick from the list (template)",
        "open_caption": "Type any question; the system maps it to the closest "
                        "question type.",
        "q_label": "Question",
        "q_placeholder": "e.g. how many Class 1 mangoes? / which colours are present?",
        "examples_title": "Examples of recognised questions",
        "examples": (
            "- how many mangoes are in the image? · how many Class 2 mangoes? · "
            "is there any Reject?\n"
            "- which grades are present? · which colours are present? · "
            "how many yellow mangoes?\n"
            "- which grade is most frequent? · what is the highest grade? · "
            "are these mangoes marketable overall?\n"
            "- which grades are on the left side? · what is the colour of this mango? · "
            "what is the grade of obj_2?"),
        "select_label": "Select a question",
        "answer": "Answer",
        "meta": "question: “{q}” · type: {t} · level: {l} · "
                "answer type: {a} · route: {r}",
        "trace": "🔎 Reasoning trace (algorithm steps)",
        "all_qa": "📋 Show every question and answer for this image",
        "multi": " (multi)",
    },
}


def show_answer(st, ans, T):
    if ans.ok:
        st.success(f"**{T['answer']}:** {ans.answer}")
        st.caption(T["meta"].format(q=ans.question, t=ans.question_type,
                                    l=ans.level, a=ans.answer_type, r=ans.route))
    else:
        st.warning(ans.message)
    with st.expander(T["trace"]):
        st.json(ans.trace)


def run_ui():
    import streamlit as st

    # Bahasa bawaan boleh ditetapkan lewat env MANGOVQA_LANG (dipakai run_app_en.py).
    # Dibaca lebih dulu agar judul halaman pun sudah dalam bahasa yang benar.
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

    # Streamlit mengenali widget dari label & parameternya. Jika label ikut berganti
    # bahasa, widget dianggap baru dan nilainya kembali ke bawaan (klik "English"
    # memantul ke "Indonesia", gambar unggahan hilang). Karena itu label widget dibuat
    # TETAP dan disembunyikan; teks yang terlihat ditulis terpisah sesuai bahasa.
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
    st.markdown(f"**{T['uploader']}**")
    up = st.file_uploader("uploader", type=["jpg", "jpeg", "png"], key="uploader",
                          label_visibility="collapsed")
    if up is None:
        st.info(T["await_upload"])
        return

    # getvalue() selalu membaca seluruh isi berkas, aman dipanggil pada setiap rerun.
    file_bytes = np.frombuffer(up.getvalue(), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        st.error(T["read_fail"])
        return

    # ---- Tahap T1+T2 ----
    analysis = engine.analyze(img_bgr, lang=lang, conf=conf)

    c1, c2 = st.columns(2)
    with c1:
        st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption=T["cap_input"],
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
