import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
	page_title = "Klasifikasi Jeruk", page_icon="tangerine"
)

model = joblib.load("model_jeruk.joblib")

st.title("Kualifikasi Jeruk:tangerine:")
st.markdown("Machine Learning untuk mengklasifikasikan jeruk berdasarkan kualitas")

diameter = st.slider("Diameter", 1.0, 10.0, 7.3)
berat = st.slider("Berat", 100, 300, 210)
tebal_kulit = st.slider("Tebal Kulit", 0.10, 1.0, 0.50)
kadar_gula = st.slider("Kadar Gula", 1.0, 20.0, 11.2)
asal_daerah = st.pills("Asal Daerah", ["Jawa Tengah", "Jawa Barat", "Kalimantan"], default="Jawa Tengah")
warna = st.pills("Warna", ["hijau", "kuning", "oranye"], default="hijau")
musim_panen = st.pills("Musim Panen", [ "hujan", "kemarau"], default="hujan")

if st.button("Prediksi", type="primary") :
	data_baru = pd.DataFrame([[diameter, berat, tebal_kulit, kadar_gula, asal_daerah, warna, musim_panen]], columns=["diameter", "berat", "tebal_kulit", "kadar_gula", "asal_daerah", "warna", "musim_panen"])
	prediksi = model.predict(data_baru)[0]
	presentase = max(model.predict_proba(data_baru)[0])
	st.balloons()
	st.success(f"Model memprediksi **{prediksi}** dengan akurasi **{presentase*100:.2f}%**")

st.divider()
st.caption("Made by Isa")




