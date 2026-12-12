# GTA 6 Launch Streamer Churn Predictor (Streamlit Cloud Ready)

## Isi Paket Deploy
- `app.py`: Aplikasi utama Streamlit (dengan tampilan HTML5/CSS rata tengah + auto-fallback training).
- `requirements.txt`: Daftar library yang diinstal otomatis oleh Streamlit Cloud.
- `model_churn.pkl`: Model terbaik hasil GridSearchCV (Random Forest) siap pakai.
- `train_model.py`: Skrip CRISP-DM lengkap untuk melatih ulang model dari `gta6_streams_hourly.csv`.
- `gta6_streams_hourly.csv`: Dataset asli Kaggle.
- `static/`: Grafik evaluasi (`eda_churn_dist.png`, `roc_comparison.png`, `best_confusion_matrix.png`).
