import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications import mobilenet_v2, resnet50

PREP = {"mobilenetv2": mobilenet_v2.preprocess_input, "resnet50": resnet50.preprocess_input}

# Nama tampilan dan saran singkat untuk tiap kelas
INFO = {
    "Bacterial_spot": ("Bercak bakteri", "Hindari menyiram dari atas daun dan buang daun yang terinfeksi."),
    "Early_blight": ("Early blight (bercak kering)", "Pangkas daun bawah yang sakit dan bersihkan sisa tanaman."),
    "Late_blight": ("Late blight (busuk daun)", "Segera pisahkan tanaman. Penyakit ini cepat menyebar."),
    "Leaf_Mold": ("Jamur daun", "Kurangi kelembapan dan perbaiki sirkulasi udara."),
    "Septoria": ("Bercak Septoria", "Buang daun berbercak dan jaga daun tetap kering."),
    "Spider_mites": ("Tungau laba-laba", "Periksa bagian bawah daun untuk melihat tungau."),
    "Curl_Virus": ("Virus keriting kuning", "Pisahkan tanaman dan kendalikan serangga pembawa virus."),
    "healthy": ("Daun sehat", "Pantau tanaman secara rutin."),
}


def info(kelas_asli):
    for kunci, nilai in INFO.items():
        if kunci.lower() in kelas_asli.lower():
            return nilai
    return kelas_asli, ""


st.set_page_config(page_title="LeafGuard AI", page_icon="🍃", layout="wide")
st.markdown("""
<style>
.kepala {background:#1f4d2b; color:#f2f8ec; padding:1.6rem 2rem;
         border-radius:6px 48px 6px 48px; margin-bottom:1.2rem;}
.kepala h1 {color:#f2f8ec; margin:0; padding:0;}
.kepala p {margin:.4rem 0 0 0;}
</style>
<div class="kepala">
  <h1>🍃 LeafGuard AI</h1>
  <p>Foto satu daun tomat, lalu lihat kemungkinan penyakitnya.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def muat_model(path):
    return tf.keras.models.load_model(path, compile=False)


def prediksi(nama, gambar):
    x = np.array(gambar.resize((224, 224), Image.BILINEAR), dtype="float32")[None]
    return muat_model(f"model/{nama}.keras").predict(PREP[nama](x), verbose=0)[0]


tersedia = [n for n in PREP if Path(f"model/{n}.keras").exists()]
if not tersedia:
    st.error("Model belum ada. Letakkan file .keras di folder model.")
    st.stop()
kelas = json.loads(Path("model/kelas.json").read_text())

with st.sidebar:
    st.header("Pengaturan")
    nama = st.selectbox("Model", tersedia)
    batas = st.slider("Batas keyakinan", 0.3, 0.95, 0.6)
    st.write("Kondisi yang dikenali:")
    st.markdown("\n".join(f"- {info(k)[0]}" for k in kelas))

periksa, banding = st.tabs(["Periksa daun", "Perbandingan model"])

with periksa:
    kiri, kanan = st.columns([2, 3], gap="large")
    with kiri:
        sumber = st.radio("Sumber foto", ["Unggah file", "Kamera"], horizontal=True)
        if sumber == "Unggah file":
            file = st.file_uploader("Foto daun", type=["jpg", "jpeg", "png"])
        else:
            file = st.camera_input("Ambil foto daun")
        if file:
            gambar = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
            st.image(gambar, width=320)
    with kanan:
        if not file:
            st.info("Hasil akan muncul di sini. Gunakan foto terang, satu daun, latar polos.")
        else:
            with st.spinner("Memeriksa daun..."):
                prob = prediksi(nama, gambar)
            utama = int(prob.argmax())
            judul, saran = info(kelas[utama])
            if prob[utama] < batas:
                st.warning("Model kurang yakin. Coba foto yang lebih jelas.")
            else:
                st.subheader(judul)
                st.metric("Keyakinan model", f"{prob[utama]:.1%}")
                if "healthy" in kelas[utama]:
                    st.success(saran)
                else:
                    st.error(saran)
            st.write("Tiga kemungkinan teratas")
            for i in prob.argsort()[::-1][:3]:
                st.progress(float(prob[i]), text=f"{info(kelas[i])[0]}: {prob[i]:.1%}")

with banding:
    csv = Path("hasil/perbandingan.csv")
    if csv.exists():
        st.dataframe(pd.read_csv(csv), hide_index=True)
    for judul, awalan in [("Confusion matrix", "cm"), ("Kurva akurasi", "kurva")]:
        st.subheader(judul)
        for kolom, m in zip(st.columns(2), PREP):
            path = Path(f"hasil/{awalan}_{m}.png")
            if path.exists():
                kolom.image(str(path))

st.caption("Hanya untuk daun tomat dengan 8 kondisi. Hasil bukan diagnosis pasti.")
