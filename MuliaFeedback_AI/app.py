from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
except Exception:  # App can still run with the lexicon baseline.
    TfidfVectorizer = None
    LogisticRegression = None
    Pipeline = None

APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "muliafeedback.db"
TABLE = "feedbacks"
SERVICES = [
    "Pendaftaran", "Poli / Klinik", "IGD", "Dokter", "Perawat",
    "Farmasi", "Laboratorium", "Radiologi", "Fasilitas", "Kebersihan", "Lainnya"
]
SENTIMENTS = ["Positif", "Netral", "Negatif"]

POSITIVE_TERMS = [
    "sangat baik", "baik sekali", "pelayanan bagus", "cepat tanggap", "terima kasih",
    "ramah", "baik", "bagus", "puas", "memuaskan", "nyaman", "bersih", "cepat",
    "sigap", "membantu", "profesional", "jelas", "mudah", "teratur", "responsif",
    "informatif", "sopan", "luar biasa", "rekomendasi"
]
NEGATIVE_TERMS = [
    "sangat buruk", "tidak ramah", "kurang ramah", "tidak puas", "tidak jelas",
    "mengecewakan", "kecewa", "buruk", "lama", "lambat", "menunggu", "antri lama",
    "antre lama", "kotor", "sulit", "mahal", "kasar", "terlambat", "parah",
    "tidak membantu", "kurang nyaman", "kurang bersih", "tidak teratur", "susah"
]

st.set_page_config(
    page_title="MuliaFeedback AI",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------- Configuration ----------------------------
def get_secret(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name, default)
        return str(value) if value is not None else default
    except Exception:
        return os.getenv(name, default)


SUPABASE_URL = get_secret("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = get_secret("SUPABASE_SERVICE_ROLE_KEY", "")
ADMIN_PIN = get_secret("ADMIN_PIN", "123456")
USE_SUPABASE = bool(SUPABASE_URL and SUPABASE_KEY)


# ---------------------------- Data layer ----------------------------
def local_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_local_db() -> None:
    with local_connection() as conn:
        conn.execute(
            f"""CREATE TABLE IF NOT EXISTS {TABLE} (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                service TEXT NOT NULL,
                rating INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5),
                feedback TEXT NOT NULL,
                sentiment TEXT NOT NULL,
                sentiment_score REAL NOT NULL DEFAULT 0,
                sentiment_source TEXT NOT NULL,
                manual_label TEXT,
                is_demo INTEGER NOT NULL DEFAULT 0
            )"""
        )
        conn.commit()


def supabase_headers(prefer: str | None = None) -> dict[str, str]:
    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
    }
    if prefer:
        headers["Prefer"] = prefer
    return headers


def supabase_endpoint() -> str:
    return f"{SUPABASE_URL}/rest/v1/{TABLE}"


def get_feedbacks() -> pd.DataFrame:
    if USE_SUPABASE:
        response = requests.get(
            supabase_endpoint(),
            headers=supabase_headers(),
            params={"select": "*", "order": "created_at.desc", "limit": "5000"},
            timeout=20,
        )
        response.raise_for_status()
        records = response.json()
    else:
        with local_connection() as conn:
            rows = conn.execute(f"SELECT * FROM {TABLE} ORDER BY created_at DESC").fetchall()
            records = [dict(row) for row in rows]
    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=[
            "id", "created_at", "service", "rating", "feedback", "sentiment",
            "sentiment_score", "sentiment_source", "manual_label", "is_demo"
        ])
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0).astype(int)
    df["is_demo"] = df["is_demo"].astype(bool)
    return df


def add_feedback(service: str, rating: int, feedback: str, sentiment: str,
                 score: float, source: str, is_demo: bool = False) -> None:
    row = {
        "id": str(uuid.uuid4()),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "service": service,
        "rating": int(rating),
        "feedback": feedback.strip(),
        "sentiment": sentiment,
        "sentiment_score": float(score),
        "sentiment_source": source,
        "manual_label": None,
        "is_demo": bool(is_demo),
    }
    if USE_SUPABASE:
        response = requests.post(
            supabase_endpoint(), headers=supabase_headers("return=minimal"),
            json=row, timeout=20
        )
        response.raise_for_status()
    else:
        with local_connection() as conn:
            conn.execute(
                f"""INSERT INTO {TABLE}
                (id, created_at, service, rating, feedback, sentiment,
                 sentiment_score, sentiment_source, manual_label, is_demo)
                VALUES (:id, :created_at, :service, :rating, :feedback, :sentiment,
                        :sentiment_score, :sentiment_source, :manual_label, :is_demo)""",
                {**row, "is_demo": int(is_demo)},
            )
            conn.commit()


def update_manual_label(record_id: str, label: str | None) -> None:
    if USE_SUPABASE:
        response = requests.patch(
            supabase_endpoint(),
            headers=supabase_headers("return=minimal"),
            params={"id": f"eq.{record_id}"},
            json={"manual_label": label}, timeout=20,
        )
        response.raise_for_status()
    else:
        with local_connection() as conn:
            conn.execute(f"UPDATE {TABLE} SET manual_label = ? WHERE id = ?", (label, record_id))
            conn.commit()


def delete_demo_records() -> int:
    if USE_SUPABASE:
        response = requests.delete(
            supabase_endpoint(), headers=supabase_headers("return=representation"),
            params={"is_demo": "eq.true", "select": "id"}, timeout=20,
        )
        response.raise_for_status()
        return len(response.json()) if response.content else 0
    with local_connection() as conn:
        cur = conn.execute(f"DELETE FROM {TABLE} WHERE is_demo = 1")
        conn.commit()
        return cur.rowcount


def insert_demo_records() -> int:
    samples = [
        ("Pendaftaran", 5, "Petugas pendaftaran ramah dan prosesnya cepat."),
        ("Poli / Klinik", 4, "Dokter menjelaskan kondisi dengan jelas dan sopan."),
        ("Farmasi", 3, "Obat tersedia, tetapi saya menunggu cukup lama."),
        ("IGD", 5, "Petugas sigap dan membantu dengan baik."),
        ("Fasilitas", 2, "Ruang tunggu kurang bersih dan terasa panas."),
        ("Laboratorium", 4, "Pelayanan baik, alur pemeriksaan cukup mudah."),
        ("Pendaftaran", 2, "Antrean terlalu lama dan informasi kurang jelas."),
        ("Perawat", 5, "Perawat ramah, sopan, dan sangat membantu."),
        ("Radiologi", 3, "Pelayanan cukup, tidak ada kendala berarti."),
        ("Kebersihan", 1, "Toilet kotor dan fasilitas kurang nyaman."),
        ("Poli / Klinik", 4, "Dokter baik, tetapi waktu tunggu agak lama."),
        ("Farmasi", 5, "Petugas farmasi cepat dan memberikan penjelasan."),
    ]
    for service, rating, comment in samples:
        sentiment, score, source = classify_sentiment(comment)
        add_feedback(service, rating, comment, sentiment, score, source, is_demo=True)
    return len(samples)


# ---------------------------- Sentiment analysis ----------------------------
def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text)


def lexicon_sentiment(text: str) -> tuple[str, float, str]:
    normalized = normalize_text(text)
    positive = sum(2 if len(term.split()) > 1 else 1 for term in POSITIVE_TERMS if term in normalized)
    negative = sum(2 if len(term.split()) > 1 else 1 for term in NEGATIVE_TERMS if term in normalized)
    score = float(positive - negative)
    if score > 0:
        label = "Positif"
    elif score < 0:
        label = "Negatif"
    else:
        label = "Netral"
    return label, score, "Kamus sentimen (baseline)"


@st.cache_resource(show_spinner=False)
def build_ml_model(texts: tuple[str, ...], labels: tuple[str, ...]):
    if Pipeline is None or TfidfVectorizer is None or LogisticRegression is None:
        return None
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=5000, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    model.fit(list(texts), list(labels))
    return model


def model_from_feedbacks(df: pd.DataFrame):
    if df.empty or "manual_label" not in df.columns:
        return None, 0, {}
    labeled = df[df["manual_label"].isin(SENTIMENTS) & df["feedback"].notna()].copy()
    counts = labeled["manual_label"].value_counts().to_dict()
    # Minimum 5 human-verified labels per sentiment before enabling ML predictions.
    enough = all(counts.get(label, 0) >= 5 for label in SENTIMENTS)
    if not enough:
        return None, len(labeled), counts
    texts = tuple(labeled["feedback"].astype(str).tolist())
    labels = tuple(labeled["manual_label"].astype(str).tolist())
    model = build_ml_model(texts, labels)
    return model, len(labeled), counts


def classify_sentiment(text: str, model=None) -> tuple[str, float, str]:
    if model is not None:
        try:
            prediction = str(model.predict([text])[0])
            # Decision score is deliberately not called a probability/confidence.
            return prediction, 0.0, "TF-IDF + Logistic Regression (data berlabel petugas)"
        except Exception:
            pass
    return lexicon_sentiment(text)


# ---------------------------- UI helpers ----------------------------
def render_header() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">RS MULIA RAYA · DIGITAL HEALTH INNOVATION</div>
          <div class="hero-title">MuliaFeedback <span>AI</span></div>
          <div class="hero-subtitle">Sistem pengumpulan masukan dan analisis kepuasan pasien</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sentiment_badge(label: str) -> str:
    mapping = {"Positif": "🟢 Positif", "Netral": "🟡 Netral", "Negatif": "🔴 Negatif"}
    return mapping.get(label, label)


def render_feedback_form(model=None) -> None:
    st.subheader("Sampaikan masukan Anda")
    st.write("Masukan Anda membantu rumah sakit mengevaluasi dan meningkatkan kualitas pelayanan.")
    st.info("Mohon jangan menuliskan nama, NIK, nomor rekam medis, nomor telepon, alamat, diagnosis, atau rincian medis pribadi pada kolom komentar.")
    with st.form("feedback_form", clear_on_submit=True):
        service = st.selectbox("Layanan yang ingin dinilai", SERVICES)
        rating = st.select_slider("Bagaimana penilaian Anda terhadap layanan ini?", options=[1, 2, 3, 4, 5], value=5,
                                  format_func=lambda x: {1: "1 · Sangat tidak puas", 2: "2 · Tidak puas", 3: "3 · Cukup", 4: "4 · Puas", 5: "5 · Sangat puas"}[x])
        comment = st.text_area("Komentar atau saran", placeholder="Contoh: Petugas pendaftaran ramah, tetapi waktu antrean masih cukup lama.", max_chars=1000, height=130)
        consent = st.checkbox("Saya memahami bahwa masukan ini akan digunakan untuk evaluasi pelayanan sesuai ketentuan privasi yang berlaku.")
        submitted = st.form_submit_button("Kirim masukan", type="primary", use_container_width=True)
    if submitted:
        if not comment.strip():
            st.error("Komentar atau saran perlu diisi.")
        elif len(comment.strip()) < 8:
            st.error("Mohon berikan komentar sedikit lebih jelas (minimal 8 karakter).")
        elif not consent:
            st.error("Mohon setujui pernyataan penggunaan masukan sebelum mengirim.")
        else:
            sentiment, score, source = classify_sentiment(comment, model)
            try:
                add_feedback(service, rating, comment, sentiment, score, source)
                st.success("Terima kasih. Masukan Anda berhasil dikirim.")
                st.caption(f"Klasifikasi awal komentar: {sentiment_badge(sentiment)}. Hasil ini merupakan analisis otomatis dan bukan penilaian klinis.")
            except Exception as exc:
                st.error(f"Masukan belum berhasil disimpan. Periksa koneksi atau konfigurasi penyimpanan. Detail: {exc}")


def admin_login() -> bool:
    if st.session_state.get("admin_logged_in", False):
        c1, c2 = st.columns([5, 1])
        c1.caption("Mode administrator aktif")
        if c2.button("Keluar", use_container_width=True):
            st.session_state.admin_logged_in = False
            st.rerun()
        return True
    st.subheader("Masuk administrator")
    st.caption("Area ini hanya untuk petugas yang diberi kewenangan.")
    with st.form("admin_login_form"):
        pin = st.text_input("PIN administrator", type="password")
        submit = st.form_submit_button("Masuk", type="primary")
    if submit:
        if hashlib.sha256(pin.encode()).hexdigest() == hashlib.sha256(ADMIN_PIN.encode()).hexdigest():
            st.session_state.admin_logged_in = True
            st.rerun()
        else:
            st.error("PIN tidak sesuai.")
    return False


def render_demo_controls() -> None:
    with st.expander("Data simulasi untuk demonstrasi"):
        st.caption("Data ini hanya contoh buatan dan bukan data RS Mulia Raya atau pasien sungguhan.")
        a, b = st.columns(2)
        if a.button("Tambahkan 12 contoh simulasi", key="add_demo_records"):
            try:
                n = insert_demo_records()
                st.success(f"{n} baris simulasi ditambahkan.")
                st.rerun()
            except Exception as exc:
                st.error(f"Gagal menambahkan data simulasi: {exc}")
        if b.button("Hapus semua data simulasi", key="delete_demo_records"):
            try:
                n = delete_demo_records()
                st.success(f"{n} baris simulasi dihapus.")
                st.rerun()
            except Exception as exc:
                st.error(f"Gagal menghapus data simulasi: {exc}")


def admin_dashboard(df: pd.DataFrame) -> None:
    st.subheader("Dashboard masukan pasien")
    render_demo_controls()
    if df.empty:
        st.info("Belum ada masukan. Tambahkan data simulasi di atas untuk demonstrasi atau gunakan formulir Kirim Masukan untuk mengumpulkan masukan.")
        return

    with st.expander("Filter data", expanded=True):
        c1, c2, c3 = st.columns(3)
        include_demo = c1.checkbox("Tampilkan data simulasi", value=True)
        all_services = sorted(df["service"].dropna().unique().tolist())
        selected_services = c2.multiselect("Filter layanan", all_services, default=all_services)
        selected_sentiments = c3.multiselect("Filter sentimen", SENTIMENTS, default=SENTIMENTS)
        start_date = c1.date_input("Dari tanggal", value=(df["created_at"].min().date() if pd.notna(df["created_at"].min()) else date.today()))
        end_date = c2.date_input("Sampai tanggal", value=date.today())
    filtered = df.copy()
    if not include_demo:
        filtered = filtered[~filtered["is_demo"]]
    filtered = filtered[filtered["service"].isin(selected_services) & filtered["sentiment"].isin(selected_sentiments)]
    if "created_at" in filtered:
        dates = filtered["created_at"].dt.date
        filtered = filtered[(dates >= start_date) & (dates <= end_date)]

    total = len(filtered)
    avg_rating = filtered["rating"].mean() if total else 0
    positive_pct = (filtered["sentiment"].eq("Positif").mean() * 100) if total else 0
    negative_pct = (filtered["sentiment"].eq("Negatif").mean() * 100) if total else 0
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah masukan", f"{total:,}")
    m2.metric("Rata-rata rating", f"{avg_rating:.2f} / 5" if total else "—")
    m3.metric("Sentimen positif", f"{positive_pct:.1f}%")
    m4.metric("Sentimen negatif", f"{negative_pct:.1f}%")

    if total:
        left, right = st.columns(2)
        with left:
            st.markdown("**Distribusi sentimen**")
            sentiment_counts = filtered["sentiment"].value_counts().reindex(SENTIMENTS, fill_value=0)
            st.bar_chart(sentiment_counts)
        with right:
            st.markdown("**Rata-rata rating per layanan**")
            rating_by_service = filtered.groupby("service")["rating"].mean().sort_values(ascending=False)
            st.bar_chart(rating_by_service)
        st.markdown("**Daftar masukan**")
        display_df = filtered.sort_values("created_at", ascending=False)[
            ["created_at", "service", "rating", "feedback", "sentiment", "sentiment_source", "manual_label", "is_demo"]
        ].copy()
        display_df["created_at"] = display_df["created_at"].dt.strftime("%Y-%m-%d %H:%M")
        display_df.columns = ["Waktu", "Layanan", "Rating", "Komentar", "Sentimen AI", "Metode", "Label petugas", "Data simulasi"]
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        csv_data = filtered.drop(columns=[], errors="ignore").to_csv(index=False).encode("utf-8-sig")
        st.download_button("Unduh data terfilter (CSV)", data=csv_data,
                           file_name="muliafeedback_masukan.csv", mime="text/csv")

    st.divider()
    st.markdown("**Validasi sentimen oleh petugas**")
    st.caption("Pilih label yang benar berdasarkan pembacaan komentar. Label manusia ini dapat menjadi data latih model klasifikasi berikutnya.")
    unlabeled_or_all = df[df["manual_label"].isna() | (df["manual_label"] == "")].copy()
    if unlabeled_or_all.empty:
        st.success("Semua masukan yang tersedia sudah memiliki label validasi petugas.")
    else:
        options = {f"{row['created_at'].strftime('%Y-%m-%d %H:%M') if pd.notna(row['created_at']) else 'Waktu tidak tersedia'} · {row['service']} · {str(row['feedback'])[:75]}": row["id"]
                   for _, row in unlabeled_or_all.head(100).iterrows()}
        choice = st.selectbox("Pilih komentar untuk divalidasi", list(options.keys()))
        chosen_id = options[choice]
        chosen_row = unlabeled_or_all[unlabeled_or_all["id"] == chosen_id].iloc[0]
        st.write(f"**Komentar:** {chosen_row['feedback']}")
        current = st.selectbox("Label sentimen yang benar", SENTIMENTS, key="manual_label_choice")
        if st.button("Simpan label validasi"):
            try:
                update_manual_label(str(chosen_id), current)
                st.success("Label validasi berhasil disimpan.")
                st.rerun()
            except Exception as exc:
                st.error(f"Gagal menyimpan label: {exc}")

    model, labeled_count, counts = model_from_feedbacks(df)
    st.markdown("**Kesiapan model pembelajaran mesin**")
    st.write(f"Jumlah komentar yang telah diberi label oleh petugas: **{labeled_count}**")
    st.write(" · ".join([f"{lab}: {counts.get(lab, 0)}" for lab in SENTIMENTS]))
    if model is not None:
        st.success("Model TF-IDF + Logistic Regression aktif. Model dilatih dari masukan yang sudah divalidasi petugas.")
    else:
        st.warning("Model ML belum diaktifkan. Diperlukan minimal 5 komentar berlabel manusia untuk masing-masing kelas (positif, netral, negatif). Saat ini aplikasi menggunakan kamus sentimen sebagai baseline.")



def render_about() -> None:
    st.subheader("Tentang MuliaFeedback AI")
    st.markdown(
        """
        MuliaFeedback AI adalah prototipe untuk mengumpulkan penilaian dan saran masyarakat
        mengenai pelayanan rumah sakit, kemudian menyajikannya sebagai ringkasan dan analisis
        sentimen untuk membantu evaluasi mutu pelayanan.

        **Fitur prototipe**
        - Form masukan tanpa meminta identitas pasien.
        - Penilaian kepuasan skala 1–5.
        - Klasifikasi sentimen komentar.
        - Dashboard ringkasan untuk administrator.
        - Ekspor data ke CSV.
        - Validasi label sentimen oleh petugas untuk pengembangan model.

        **Catatan tentang AI**

        Pada tahap awal, klasifikasi menggunakan kamus sentimen sederhana sebagai baseline.
        Jika petugas telah memvalidasi cukup banyak komentar, aplikasi dapat melatih model
        TF-IDF + Logistic Regression. Hasil klasifikasi tetap perlu ditinjau manusia dan
        tidak boleh dipakai untuk mengambil keputusan klinis.
        """
    )
    st.warning("Ini adalah prototipe akademik, bukan sistem resmi rumah sakit. Jangan masukkan data pribadi atau informasi medis pasien. Sebelum digunakan publik, rumah sakit perlu menyetujui isi formulir, kebijakan privasi, petugas administrator, dan mekanisme penyimpanan data.")


# ---------------------------- Main ----------------------------
init_local_db()
render_header()

with st.sidebar:
    st.markdown("### Navigasi")
    page = st.radio("Pilih halaman", ["Kirim Masukan", "Dashboard Admin", "Tentang Aplikasi"], label_visibility="collapsed")
    st.divider()
    st.caption("**Status penyimpanan**")
    if USE_SUPABASE:
        st.success("Database online (Supabase)")
    else:
        st.info("Database lokal (SQLite)")
    st.caption("Mode prototipe · Bukan untuk keputusan klinis")

try:
    current_df = get_feedbacks()
except Exception as exc:
    current_df = pd.DataFrame(columns=["id", "created_at", "service", "rating", "feedback", "sentiment", "sentiment_score", "sentiment_source", "manual_label", "is_demo"])
    st.error(f"Tidak dapat membaca database: {exc}")

current_model, _, _ = model_from_feedbacks(current_df)

if page == "Kirim Masukan":
    render_feedback_form(current_model)
elif page == "Dashboard Admin":
    if admin_login():
        try:
            admin_df = get_feedbacks()
            admin_dashboard(admin_df)
        except Exception as exc:
            st.error(f"Dashboard tidak dapat memuat data: {exc}")
else:
    render_about()

st.markdown("<div class='footer'>MuliaFeedback AI · Prototipe kolaborasi akademik dan RS Mulia Raya</div>", unsafe_allow_html=True)

st.markdown(
    """
    <style>
      .stApp { background: #f7f9fc; }
      .hero { padding: 1.5rem 1.7rem; border-radius: 18px; margin: .2rem 0 1.4rem 0;
              background: linear-gradient(115deg, #0b3558 0%, #126b78 100%); color: white; }
      .hero-kicker { font-size: .72rem; letter-spacing: .14em; font-weight: 700; opacity: .78; }
      .hero-title { font-size: 2.45rem; font-weight: 800; line-height: 1.15; margin-top: .4rem; }
      .hero-title span { color: #8ce2d4; }
      .hero-subtitle { margin-top: .45rem; font-size: 1rem; opacity: .9; }
      .footer { text-align:center; color:#788596; font-size:.78rem; padding:1.8rem 0 .5rem 0; }
      div[data-testid="stMetric"] { background:white; padding: .8rem 1rem; border-radius: 12px; border: 1px solid #e5eaf0; }
      div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] { background:#126b78; border-color:#126b78; }
    </style>
    """,
    unsafe_allow_html=True,
)
