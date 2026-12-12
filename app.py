import os
import subprocess
import sys
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="GTA 6 Kick Streamer Churn Predictor",
    page_icon="🎮",
    layout="wide",
)

# CSS & HTML5 dengan .hero-sub rata tengah (!important agar tidak tertimpa CSS bawaan Streamlit)
st.markdown(
    """
    <style>
        .hero-box {
            background: linear-gradient(135deg, #1a1025 0%, #0d1b2a 55%, #111827 100%);
            border: 1px solid #2d3748;
            border-radius: 16px;
            padding: 28px 24px;
            margin-bottom: 22px;
            text-align: center;
        }
        .hero-badge {
            display: inline-block;
            background: rgba(83, 252, 24, 0.14);
            color: #53fc18;
            border: 1px solid rgba(83, 252, 24, 0.4);
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            margin-bottom: 10px;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            background: linear-gradient(90deg, #ff2a85, #00f5d4);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 6px 0 10px 0;
            text-align: center !important;
        }
        .hero-box p,
        .hero-sub {
            color: #cbd5e1 !important;
            font-size: 0.98rem !important;
            max-width: 760px !important;
            margin: 0 auto !important;
            text-align: center !important;
            display: block !important;
        }
        .result-card-high {
            background: rgba(239, 68, 68, 0.12);
            border: 1px solid rgba(239, 68, 68, 0.5);
            border-radius: 12px;
            padding: 18px;
            margin-top: 12px;
        }
        .result-card-low {
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.5);
            border-radius: 12px;
            padding: 18px;
            margin-top: 12px;
        }
        .metric-mini {
            color: #00f5d4;
            font-weight: 600;
            font-size: 0.92rem;
            margin: 8px 0;
        }
    </style>

    <header class="hero-box">
        <span class="hero-badge">CRISP-DM END-TO-END MACHINE LEARNING &bull; STREAMLIT</span>
        <h1 class="hero-title">GTA 6 Launch Streamer Churn Predictor</h1>
        <p class="hero-sub">
            Prediksi apakah streamer di <strong>Kick.com</strong> berpotensi berhenti melakukan <em>live streaming</em>
            GTA 6 setelah periode awal peluncuran menggunakan perbandingan <strong>Logistic Regression, Random Forest, &amp; SVM</strong>.
        </p>
    </header>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifact(path: str = "model_churn.pkl"):
    # Jika model_churn.pkl belum ada saat deploy di Streamlit Cloud, jalankan train_model.py otomatis
    if not os.path.exists(path):
        if os.path.exists("train_model.py") and os.path.exists("gta6_streams_hourly.csv"):
            with st.spinner("Melatih model pertama kali, harap tunggu sekitar 20-30 detik..."):
                subprocess.run([sys.executable, "train_model.py"], check=True)
        else:
            st.error("File `model_churn.pkl` maupun dataset tidak ditemukan.")
            st.stop()
    return joblib.load(path)


artifact = load_artifact("model_churn.pkl")
model = artifact["model"]
best_model_name = artifact["model_name"]
feature_cols = artifact["feature_cols"]
metrics_table = artifact["metrics_table"]

st.info(f"Model Terbaik Terpilih (berdasarkan tuning GridSearchCV & evaluasi): **{best_model_name}**")

col_left, col_right = st.columns([1, 1.15], gap="large")

with col_left:
    st.subheader("1. Input Data Performa Streamer")
    st.caption("Masukkan nilai metrik streamer pada periode observasi awal.")

    with st.form("churn_prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            streaming_hours = st.number_input(
                "Durasi Streaming (Jam)", min_value=1, max_value=200, value=3, step=1
            )
            avg_viewers = st.number_input(
                "Rata-rata Penonton (Avg)", min_value=0.0, value=120.0, step=5.0
            )
            first_viewers = st.number_input(
                "Penonton Jam Pertama", min_value=0, value=180, step=5
            )
        with c2:
            start_hour = st.number_input(
                "Jam Mulai Siaran (0 - 23)", min_value=0, max_value=23, value=20, step=1
            )
            max_viewers = st.number_input(
                "Puncak Penonton (Max)", min_value=0, value=250, step=5
            )
            last_viewers = st.number_input(
                "Penonton Jam Terakhir", min_value=0, value=80, step=5
            )

        std_viewers = st.number_input(
            "Standar Deviasi Penonton (Fluktuasi)", min_value=0.0, value=45.0, step=1.0
        )

        submitted = st.form_submit_button("Prediksi Status Churn", use_container_width=True)

with col_right:
    st.subheader("2. Hasil Prediksi & Rekomendasi")

    if submitted:
        viewer_diff = last_viewers - first_viewers
        viewer_growth_ratio = (last_viewers + 1.0) / (first_viewers + 1.0)

        input_df = pd.DataFrame(
            [
                {
                    "streaming_hours": float(streaming_hours),
                    "avg_viewers": float(avg_viewers),
                    "max_viewers": float(max_viewers),
                    "std_viewers": float(std_viewers),
                    "first_viewers": float(first_viewers),
                    "last_viewers": float(last_viewers),
                    "start_hour": int(start_hour),
                    "viewer_diff": float(viewer_diff),
                    "viewer_growth_ratio": float(viewer_growth_ratio),
                }
            ]
        )[feature_cols]

        pred_class = int(model.predict(input_df)[0])
        churn_prob = float(model.predict_proba(input_df)[0][1]) * 100.0
        retain_prob = 100.0 - churn_prob

        if pred_class == 1:
            st.markdown(
                f"""
                <div class="result-card-high">
                    <h4>⚠️ BERISIKO CHURN (Berhenti Streaming GTA 6)</h4>
                    <p>Probabilitas Churn: <strong>{churn_prob:.2f}%</strong> | Probabilitas Bertahan: <strong>{retain_prob:.2f}%</strong></p>
                    <p class="metric-mini">Selisih Penonton: {viewer_diff:+.1f} | Rasio Pertumbuhan: {viewer_growth_ratio:.2f}x</p>
                    <p><strong>Rekomendasi:</strong> Berikan dorongan visibilitas kategori/halaman depan Kick, promo event komunitas, atau jadwal tayang di jam puncak agar kreator tidak berhenti.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-card-low">
                    <h4>✅ BERTAHAN (Potensi Lanjut Streaming GTA 6)</h4>
                    <p>Probabilitas Churn: <strong>{churn_prob:.2f}%</strong> | Probabilitas Bertahan: <strong>{retain_prob:.2f}%</strong></p>
                    <p class="metric-mini">Selisih Penonton: {viewer_diff:+.1f} | Rasio Pertumbuhan: {viewer_growth_ratio:.2f}x</p>
                    <p><strong>Rekomendasi:</strong> Streamer memiliki retensi yang cukup solid. Dorong konsistensi jadwal dan interaksi chat/komunitas untuk menjaga loyalitas audiens.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.progress(min(max(churn_prob / 100.0, 0.0), 1.0), text=f"Tingkat Risiko Churn: {churn_prob:.2f}%")
    else:
        st.write("Isi data streamer di sebelah kiri lalu klik **Prediksi Status Churn** untuk melihat hasil.")

st.divider()
st.subheader("3. Perbandingan 3 Algoritma (GridSearchCV)")

df_metrics = pd.DataFrame(metrics_table)
st.dataframe(df_metrics, use_container_width=True, hide_index=True)

st.subheader("4. Visualisasi EDA & Evaluasi Model")
g1, g2, g3 = st.columns(3)

with g1:
    if os.path.exists("static/eda_churn_dist.png"):
        st.image("static/eda_churn_dist.png", caption="Distribusi Target Churn", use_container_width=True)

with g2:
    if os.path.exists("static/roc_comparison.png"):
        st.image("static/roc_comparison.png", caption="ROC Curve (LogReg, RF, SVM)", use_container_width=True)

with g3:
    if os.path.exists("static/best_confusion_matrix.png"):
        st.image("static/best_confusion_matrix.png", caption=f"Confusion Matrix ({best_model_name})", use_container_width=True)
