import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Tier Kepatuhan MBG", layout="centered")

MODEL_FILE = "mbg_random_forest.joblib"
SCALER_FILE = "scaler_stats.joblib"

# Rentang data training (hasil cleaning + capping outlier). Input di luar rentang
# tetap diproses, tetapi pengguna diberi peringatan.
RENTANG = {
    "suhu":  (50.0, 72.0),
    "waste": (1.0, 28.1),
    "spoil": (0.43, 5.27),
    "lokal": (37.0, 100.0),
}


@st.cache_resource
def muat_artefak():
    bundle = joblib.load(MODEL_FILE)
    stat = joblib.load(SCALER_FILE)
    return bundle["model"], bundle["fitur"], bundle["label_names"], stat


try:
    model, fitur, label_names, stat = muat_artefak()
except FileNotFoundError as e:
    st.error(f"File tidak ditemukan: {e.filename}. Pastikan file .joblib ada di folder yang sama dengan app.py.")
    st.stop()

st.title("Prediksi tier kepatuhan paket MBG")
st.caption("Model: Random Forest. Hasil berupa prediksi, bukan keputusan resmi BGN.")

c1, c2 = st.columns(2)
suhu  = c1.number_input("Suhu makanan saat tiba (°C)", 0.0, 100.0, 65.0, step=0.5)
waste = c2.number_input("Plate waste (%)", 0.0, 100.0, 13.0, step=0.5)
spoil = c1.number_input("Spoilage risk index (0-10)", 0.0, 10.0, 1.8, step=0.1)
lokal = c2.number_input("Sumber petani lokal (%)", 0.0, 100.0, 75.0, step=1.0)
total = c1.number_input("Total biaya per porsi (Rp)", 0.0, 100000.0, 13500.0, step=100.0)
bahan = c2.number_input("Biaya bahan baku per porsi (Rp)", 0.0, 100000.0, 11300.0, step=100.0)

if st.button("Prediksi", type="primary"):
    if total < bahan:
        st.warning("Total biaya lebih kecil dari biaya bahan baku, sehingga biaya logistik bernilai negatif. Periksa kembali input.")

    luar = [nama for nama, nilai, kunci in [("Suhu tiba", suhu, "suhu"), ("Plate waste", waste, "waste"),
                                           ("Spoilage risk", spoil, "spoil"), ("Sumber petani lokal", lokal, "lokal")]
            if not (RENTANG[kunci][0] <= nilai <= RENTANG[kunci][1])]
    if luar:
        st.info("Di luar rentang data training: " + ", ".join(luar) + ". Prediksi pada nilai seperti ini kurang dapat diandalkan.")

    mentah = {
        "food_arrival_temperature_celsius": suhu,
        "plate_waste_percentage": waste,
        "spoilage_risk_index": spoil,
        "local_farmer_sourcing_pct": lokal,
        "logistics_overhead_idr": total - bahan,
    }
    baris = {k: (v - stat["mean"][k]) / stat["scale"][k] for k, v in mentah.items()}
    baris["arrival_temp_below_60c"] = int(suhu < 60)

    X = pd.DataFrame([baris])[fitur]
    kode = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]

    st.subheader(f"Prediksi: {label_names[kode]}")
    st.caption(f"Suhu tiba {'di bawah' if suhu < 60 else 'di atas'} 60 °C | biaya logistik Rp{int(total - bahan):,}".replace(",", "."))
    hasil = pd.Series(proba, index=[label_names[int(i)] for i in model.classes_], name="probabilitas")
    st.bar_chart(hasil)
    st.dataframe((hasil * 100).round(1).rename("probabilitas (%)"))

with st.expander("Tentang model dan keterbatasan"):
    st.write(
        "Model dilatih pada dataset MBG hasil preprocessing (cleaning, capping outlier, SMOTE-NC pada data train). "
        "Skor evaluasi yang sangat tinggi kemungkinan karena label tier pada dataset dibentuk dari aturan pada fitur tertentu, "
        "sehingga hasilnya tidak boleh dianggap sebagai kemampuan generalisasi ke data lapangan nyata."
    )
