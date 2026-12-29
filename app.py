from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="MBG Kelompok 4", layout="wide")

MODEL_FILE = "mbg_random_forest.joblib"
SCALER_FILE = "scaler_stats.joblib"
DATA_FILE = Path(__file__).parent / "data_dashboard.csv"

# Nama kolom di data_dashboard.csv. SESUAIKAN bila berbeda (nilai harus belum di-scaling).
KOL_TIER = "bgn_program_compliance_tier"
KOL_KLASTER = "regional_cluster"
KOL_MODA = "delivery_transport_mode"
KOL_SUHU = "food_arrival_temperature_celsius"
KOL_WASTE = "plate_waste_percentage"
KOL_LOKAL = "local_farmer_sourcing_pct"

TIER = ["Non-Compliant", "Marginal", "Standard", "Exemplary"]  # urutan kode 0-3
WARNA = dict(zip(TIER, ["#E5534B", "#F0883E", "#3B9AE1", "#3FB950"]))

# Nama panjang di dataset/model menjadi nama singkat di grafik
PENDEK = {"Non-Compliant-Intervention-Required": "Non-Compliant", "Marginal-Quality-At-Risk": "Marginal",
          "Standard-Compliant": "Standard", "Exemplary-Gold-Standard": "Exemplary"}

RENTANG = {"suhu": (50.0, 72.0), "waste": (1.0, 28.1), "spoil": (0.43, 5.27), "lokal": (37.0, 100.0)}

st.markdown("""<style>
.block-container {padding-top: 3.5rem; max-width: 1200px;}
[data-testid="stMetric"] {background:#171B22; border:1px solid #2D333B; border-radius:10px; padding:12px 16px;}
[data-testid="stMetric"] [data-testid="stMetricLabel"] * {color:#C9D1D9 !important; font-size:0.95rem;}
[data-testid="stMetric"] [data-testid="stMetricValue"], [data-testid="stMetric"] [data-testid="stMetricValue"] * {color:#FFFFFF !important; font-weight:700;}
</style>""", unsafe_allow_html=True)


def angka(x, desimal=0):
    """Format angka gaya Indonesia: 13.000 dan 62,9."""
    return f"{x:,.{desimal}f}".translate(str.maketrans(",.", ".,"))


@st.cache_resource
def muat_artefak():
    bundle = joblib.load(MODEL_FILE)
    stat = joblib.load(SCALER_FILE)
    return bundle["model"], bundle["fitur"], bundle["label_names"], stat


@st.cache_data
def muat_data(sumber):
    df = pd.read_csv(sumber)
    if KOL_TIER in df:
        df[KOL_TIER] = df[KOL_TIER].replace(PENDEK)
    return df


def tampil(judul, fig, tinggi=300):
    fig.update_layout(height=tinggi, margin=dict(l=10, r=10, t=10, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=-0.2))
    with st.container(border=True):
        st.markdown(f"**{judul}**")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def donat(label, nilai, tengah=""):
    fig = go.Figure(go.Pie(
        labels=list(label), values=list(nilai), hole=0.6, sort=False, direction="clockwise",
        marker=dict(colors=[WARNA.get(l, "#8B949E") for l in label], line=dict(color="#0E1117", width=3)),
        textinfo="percent", textposition="inside",
        hovertemplate="%{label}: %{percent}<extra></extra>"))
    if tengah:
        fig.add_annotation(text=tengah, showarrow=False, font=dict(size=18))
    return fig


def halaman_dashboard():
    st.title("Dashboard data MBG")
    st.caption("Sebaran fitur yang dipakai model dan komposisi tier kepatuhan paket.")

    if not Path(DATA_FILE).exists():
        st.error("data_dashboard.csv belum ada di repository. Simpan di folder yang sama dengan app.py, lalu commit dan push.")
        return
    df = muat_data(DATA_FILE)

    kurang = [k for k in (KOL_TIER, KOL_SUHU) if k not in df]
    if kurang:
        st.error(f"Kolom tidak ditemukan: {', '.join(kurang)}. Sesuaikan nama KOL_* di app.py. "
                 f"Kolom yang tersedia: {', '.join(df.columns)}")
        return

    st.sidebar.subheader("Filter")
    for kolom, nama in [(KOL_TIER, "Tier"), (KOL_KLASTER, "Klaster"), (KOL_MODA, "Moda")]:
        if kolom in df:
            pilih = st.sidebar.multiselect(nama, sorted(df[kolom].dropna().unique()), placeholder="Semua")
            if pilih:
                df = df[df[kolom].isin(pilih)]
    if df.empty:
        st.warning("Tidak ada paket yang cocok dengan filter. Kurangi pilihan filter.")
        return

    kpi = [("Total paket", angka(len(df))),
           ("Suhu tiba", f"{angka(df[KOL_SUHU].mean(), 1)} °C"),
           ("Tiba < 60 °C", f"{angka((df[KOL_SUHU] < 60).mean() * 100, 1)}%")]
    for kolom, nama in [(KOL_WASTE, "Plate waste"), (KOL_LOKAL, "Petani lokal")]:
        if kolom in df:
            kpi.append((nama, f"{angka(df[kolom].mean(), 1)}%"))
    for c, (nama, nilai) in zip(st.columns(len(kpi)), kpi):
        c.metric(nama, nilai)

    kiri, kanan = st.columns([3, 2])
    with kiri:
        fig = go.Figure()
        batas = np.linspace(df[KOL_SUHU].min(), df[KOL_SUHU].max(), 25)
        for t in TIER:
            y, _ = np.histogram(df.loc[df[KOL_TIER] == t, KOL_SUHU].dropna(), bins=batas)
            fig.add_scatter(x=(batas[:-1] + batas[1:]) / 2, y=y, name=t, fill="tozeroy",
                            line=dict(color=WARNA[t], shape="spline"))
        tampil("Sebaran suhu tiba per tier (°C)", fig, 340)
    with kanan:
        jumlah = df[KOL_TIER].value_counts().reindex(TIER, fill_value=0)
        tampil("Distribusi tier", donat(TIER, jumlah, f"{angka(len(df))}<br>paket"), 340)

    a, b, c = st.columns(3)
    if KOL_MODA in df:
        with a:
            p = df[KOL_SUHU].lt(60).groupby(df[KOL_MODA]).mean().mul(100).sort_values(ascending=False)
            tampil("% tiba < 60 °C per moda", go.Figure(go.Bar(x=p.values, y=p.index, orientation="h",
                                                             marker_color="#3B9AE1")))
    if KOL_KLASTER in df:
        with b:
            tab = pd.crosstab(df[KOL_KLASTER], df[KOL_TIER], normalize="index") * 100
            fig = go.Figure([go.Bar(x=tab.index, y=tab[t], name=t, marker_color=WARNA[t])
                             for t in TIER if t in tab])
            fig.update_layout(barmode="stack", showlegend=False)
            tampil("Tier per klaster wilayah (%)", fig)
    if KOL_WASTE in df:
        with c:
            s = df.sample(min(len(df), 500), random_state=42)
            fig = go.Figure([go.Scatter(x=g[KOL_SUHU], y=g[KOL_WASTE], mode="markers", name=t,
                                        marker=dict(color=WARNA.get(t), size=5))
                             for t, g in s.groupby(KOL_TIER)])
            fig.update_layout(showlegend=False)
            tampil("Suhu vs plate waste", fig)


def halaman_prediksi():
    try:
        model, fitur, label_names, stat = muat_artefak()
    except FileNotFoundError as e:
        st.error(f"File tidak ditemukan: {e.filename}. Pastikan file .joblib ada di folder yang sama dengan app.py.")
        return

    st.title("Prediksi tier kepatuhan paket MBG")
    st.caption("Model: Random Forest. Hasil berupa prediksi, bukan keputusan resmi BGN.")

    with st.form("input"):
        c1, c2 = st.columns(2)
        suhu = c1.number_input("Suhu makanan saat tiba (°C)", 0.0, 100.0, 65.0, step=0.5)
        waste = c2.number_input("Plate waste (%)", 0.0, 100.0, 13.0, step=0.5)
        spoil = c1.number_input("Spoilage risk index (0-10)", 0.0, 10.0, 1.8, step=0.1)
        lokal = c2.number_input("Sumber petani lokal (%)", 0.0, 100.0, 75.0, step=1.0)
        total = c1.number_input("Total biaya per porsi (Rp)", 0.0, 100000.0, 13500.0, step=100.0)
        bahan = c2.number_input("Biaya bahan baku per porsi (Rp)", 0.0, 100000.0, 11300.0, step=100.0)
        kirim = st.form_submit_button("Prediksi", type="primary")

    if kirim:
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
        nama = [PENDEK.get(label_names[int(i)], label_names[int(i)]) for i in model.classes_]

        st.subheader(f"Prediksi: {label_names[kode]}")
        st.caption(f"Suhu tiba {'di bawah' if suhu < 60 else 'minimal'} 60 °C. Biaya logistik Rp{angka(total - bahan)}.")
        kiri, kanan = st.columns([3, 2])
        with kiri:
            tampil("Persentase probabilitas per tier", donat(nama, proba))
        kanan.dataframe(pd.DataFrame({"Tier": nama, "Probabilitas (%)": (proba * 100).round(1)}),
                        hide_index=True, width="stretch")

    with st.expander("Tentang model dan keterbatasan"):
        st.write(
            "Model dilatih pada dataset MBG hasil preprocessing (cleaning, capping outlier, SMOTE-NC pada data train). "
            "Skor evaluasi yang sangat tinggi kemungkinan karena label tier pada dataset dibentuk dari aturan pada fitur tertentu, "
            "sehingga hasilnya tidak boleh dianggap sebagai kemampuan generalisasi ke data lapangan nyata."
        )


st.sidebar.header("MBG Kelompok 4")
# Dashboard menjadi halaman pertama, sebelum input prediksi.
st.navigation([
    st.Page(halaman_dashboard, title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page(halaman_prediksi, title="Prediksi", icon=":material/target:"),
]).run()