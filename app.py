import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications import mobilenet_v2, resnet50

PREP = {"mobilenetv2": mobilenet_v2.preprocess_input, "resnet50": resnet50.preprocess_input}
SARAN = {
    "healthy": "Daun terlihat sehat. Pantau tanaman secara rutin.",
    "Spider_mites": "Periksa bagian bawah daun untuk melihat tungau.",
    "virus": "Pisahkan tanaman yang dicurigai dan kendalikan serangga pembawa virus.",
}

st.set_page_config(page_title="LeafGuard AI", page_icon="🍃")
st.title("LeafGuard AI")
st.write("Unggah foto satu daun tomat untuk mengenali kemungkinan penyakitnya.")


@st.cache_resource
def muat_model(path):
    return tf.keras.models.load_model(path, compile=False)


tersedia = [n for n in PREP if Path(f"model/{n}.keras").exists()]
if not tersedia:
    st.error("Model belum ada. Letakkan file .keras di folder model.")
    st.stop()

kelas = json.loads(Path("model/kelas.json").read_text())
nama = st.sidebar.selectbox("Model", tersedia)
batas = st.sidebar.slider("Batas keyakinan", 0.3, 0.95, 0.6)
file = st.file_uploader("Foto daun", type=["jpg", "jpeg", "png"])

if file:
    gambar = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    st.image(gambar, width=300)
    x = np.array(gambar.resize((224, 224), Image.BILINEAR), dtype="float32")[None]
    prob = muat_model(f"model/{nama}.keras").predict(PREP[nama](x), verbose=0)[0]
    label = [k.replace("Tomato___", "").replace("_", " ") for k in kelas]
    utama = int(prob.argmax())

    if prob[utama] < batas:
        st.warning("Model kurang yakin. Coba foto yang lebih terang dengan latar polos.")
    else:
        st.subheader(f"{label[utama]} ({prob[utama]:.1%})")
        for kunci, teks in SARAN.items():
            if kunci.lower() in kelas[utama].lower():
                st.info(teks)

    top = pd.DataFrame({"Kelas": label, "Probabilitas": prob}).nlargest(3, "Probabilitas")
    st.bar_chart(top.set_index("Kelas"))

st.caption("Model hanya mengenal 8 kondisi daun tomat. Hasilnya bukan diagnosis pasti.")
