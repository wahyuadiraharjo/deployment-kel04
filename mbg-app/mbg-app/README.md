# Prediksi tier kepatuhan paket MBG (Streamlit)

File yang harus ada di repository ini:

- app.py
- requirements.txt
- mbg_random_forest.joblib  (dari notebook modelling, STEP 15)
- scaler_stats.joblib       (dari notebook preprocessing, STEP 13b)

Jalankan lokal: pip install -r requirements.txt, lalu streamlit run app.py
Deploy: share.streamlit.io -> New app -> pilih repository, branch, dan app.py.
Pilih versi Python yang sama dengan yang dipakai saat training di Advanced settings.
