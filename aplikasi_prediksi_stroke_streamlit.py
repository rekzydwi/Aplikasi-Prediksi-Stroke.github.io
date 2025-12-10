import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

st.set_page_config(page_title="Prediksi Stroke", page_icon="🏥", layout="wide")

knn_model = joblib.load('model_knn.pkl')
scaler = joblib.load('scaler.pkl')
label_encoders = joblib.load('encoder.pkl')
feature_names = joblib.load('fitur.pkl')

st.title("🏥 Sistem Prediksi Risiko Stroke")
st.write("Aplikasi ini menggunakan Machine Learning untuk memprediksi risiko stroke")
st.markdown("---")

st.sidebar.header("📋 Input Data Pasien")

jenis_kelamin = st.sidebar.selectbox("Jenis Kelamin", ["Male", "Female"])
umur = st.sidebar.slider("Umur (tahun)", 0, 100, 50)
status_nikah = st.sidebar.selectbox("Status Pernikahan", ["Yes", "No"])
pekerjaan = st.sidebar.selectbox("Jenis Pekerjaan", 
    ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
tempat_tinggal = st.sidebar.selectbox("Tempat Tinggal", ["Urban", "Rural"])

st.sidebar.subheader("🏥 Kondisi Kesehatan")
hipertensi = st.sidebar.radio("Apakah memiliki Hipertensi?", ["Tidak", "Ya"])
jantung = st.sidebar.radio("Apakah memiliki Penyakit Jantung?", ["Tidak", "Ya"])
bmi = st.sidebar.number_input("BMI (Body Mass Index)", 10.0, 60.0, 25.0, 0.5)
gula_darah = st.sidebar.number_input("Kadar Gula Darah (mg/dL)", 50.0, 300.0, 100.0, 5.0)
merokok = st.sidebar.selectbox("Status Merokok", 
    ["never smoked", "formerly smoked", "smokes", "Unknown"])

col1, col2, col3 = st.columns(3)

with col1:
    st.info("**Data Pribadi**")
    st.write("Jenis Kelamin:", jenis_kelamin)
    st.write("Umur:", umur, "tahun")
    st.write("Status Nikah:", status_nikah)
    st.write("Pekerjaan:", pekerjaan)

with col2:
    st.info("**Data Kesehatan**")
    st.write("Tempat Tinggal:", tempat_tinggal)
    st.write("Hipertensi:", hipertensi)
    st.write("Penyakit Jantung:", jantung)

with col3:
    st.info("**Pengukuran**")
    st.write("BMI:", bmi)
    st.write("Gula Darah:", gula_darah, "mg/dL")
    st.write("Status Merokok:", merokok)

st.markdown("---")

if st.button("🔍 Mulai Prediksi", type="primary", use_container_width=True):
    
    nilai_hipertensi = 1 if hipertensi == "Ya" else 0
    nilai_jantung = 1 if jantung == "Ya" else 0
    
    input_data = {
        'gender': jenis_kelamin,
        'age': umur,
        'hypertension': nilai_hipertensi,
        'heart_disease': nilai_jantung,
        'ever_married': status_nikah,
        'work_type': pekerjaan,
        'Residence_type': tempat_tinggal,
        'avg_glucose_level': gula_darah,
        'bmi': bmi,
        'smoking_status': merokok
    }
    
    df_input = pd.DataFrame([input_data])
    
    if 'gender' in df_input.columns:
        df_input['gender'] = label_encoders['gender'].transform(df_input['gender'])
    if 'ever_married' in df_input.columns:
        df_input['ever_married'] = label_encoders['ever_married'].transform(df_input['ever_married'])
    if 'work_type' in df_input.columns:
        df_input['work_type'] = label_encoders['work_type'].transform(df_input['work_type'])
    if 'Residence_type' in df_input.columns:
        df_input['Residence_type'] = label_encoders['Residence_type'].transform(df_input['Residence_type'])
    if 'smoking_status' in df_input.columns:
        df_input['smoking_status'] = label_encoders['smoking_status'].transform(df_input['smoking_status'])
    
    df_input = df_input[feature_names]
    df_input_scaled = scaler.transform(df_input)
    
    hasil_prediksi = knn_model.predict(df_input_scaled)[0]
    probabilitas_prediksi = knn_model.predict_proba(df_input_scaled)[0]
    probabilitas_stroke = probabilitas_prediksi[1] * 100
    
    if probabilitas_stroke < 33:
        tingkat_risiko = "RENDAH"
        warna_risiko = "green"
        icon_risiko = "✅"
    elif probabilitas_stroke < 67:
        tingkat_risiko = "SEDANG"
        warna_risiko = "orange"
        icon_risiko = "⚠️"
    else:
        tingkat_risiko = "TINGGI"
        warna_risiko = "red"
        icon_risiko = "🚨"
    
    st.markdown("---")
    st.header("📊 Hasil Prediksi")
    
    col_hasil1, col_hasil2, col_hasil3 = st.columns([1, 2, 1])
    
    with col_hasil2:
        st.metric(
            label="Tingkat Risiko Stroke",
            value=f"{icon_risiko} {tingkat_risiko}",
            delta=f"{probabilitas_stroke:.1f}%"
        )
    
    st.write("")
    progress_value = probabilitas_stroke / 100
    st.progress(progress_value)
    
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.success("0-33%: Risiko Rendah")
    with col_b:
        st.warning("34-66%: Risiko Sedang")
    with col_c:
        st.error("67-100%: Risiko Tinggi")
    
    st.markdown("---")
    
    st.subheader("🔍 Analisis Faktor Risiko")
    
    faktor_risiko_ditemukan = []
    
    if umur > 60:
        faktor_risiko_ditemukan.append(f"- Umur {umur} tahun (risiko meningkat di atas 60 tahun)")
    
    if nilai_hipertensi == 1:
        faktor_risiko_ditemukan.append("- Memiliki hipertensi (tekanan darah tinggi)")
    
    if nilai_jantung == 1:
        faktor_risiko_ditemukan.append("- Memiliki riwayat penyakit jantung")
    
    if bmi >= 30:
        faktor_risiko_ditemukan.append(f"- BMI {bmi:.1f} termasuk kategori obesitas")
    
    if gula_darah >= 126:
        faktor_risiko_ditemukan.append(f"- Kadar gula darah {gula_darah:.0f} mg/dL termasuk tinggi")
    
    if merokok == "smokes":
        faktor_risiko_ditemukan.append("- Masih aktif merokok")
    
    if len(faktor_risiko_ditemukan) > 0:
        st.warning("**Faktor Risiko yang Terdeteksi:**")
        for faktor in faktor_risiko_ditemukan:
            st.write(faktor)
    else:
        st.success("✅ Tidak ada faktor risiko utama yang terdeteksi. Pertahankan gaya hidup sehat!")
    
    st.markdown("---")
    
    st.subheader("💡 Rekomendasi")
    
    kolom_kiri, kolom_kanan = st.columns(2)
    
    with kolom_kiri:
        st.markdown("**✅ Yang Harus Dilakukan:**")
        
        if tingkat_risiko == "TINGGI":
            st.error("- Segera konsultasi ke dokter spesialis")
            st.error("- Lakukan pemeriksaan kesehatan menyeluruh")
            st.error("- Kontrol tekanan darah secara rutin")
        elif tingkat_risiko == "SEDANG":
            st.warning("- Jadwalkan pemeriksaan kesehatan dalam 1-2 minggu")
            st.warning("- Monitor tekanan darah dan gula darah")
            st.warning("- Mulai perubahan gaya hidup sehat")
        else:
            st.success("- Lakukan check-up kesehatan rutin 6 bulan sekali")
            st.success("- Pertahankan pola hidup sehat")
        
        st.markdown("""
        - Olahraga teratur minimal 30 menit per hari
        - Konsumsi makanan bergizi seimbang
        - Istirahat yang cukup (7-8 jam per hari)
        - Minum air putih yang cukup
        """)
    
    with kolom_kanan:
        st.markdown("**❌ Yang Harus Dihindari:**")
        st.markdown("""
        - Merokok dan konsumsi alkohol
        - Makanan tinggi garam dan lemak jenuh
        - Makanan tinggi kolesterol
        - Stress berlebihan
        - Begadang atau kurang tidur
        - Gaya hidup sedentari (kurang bergerak)
        """)
    
    st.markdown("---")
    
    st.subheader("📈 Perbandingan dengan Nilai Normal")
    
    df_perbandingan = pd.DataFrame({
        'Parameter': ['Umur', 'BMI', 'Gula Darah'],
        'Nilai Anda': [umur, bmi, gula_darah],
        'Nilai Normal': [45, 24, 95]
    })
    
    fig = px.bar(df_perbandingan, x='Parameter', y=['Nilai Anda', 'Nilai Normal'],
                 barmode='group', 
                 color_discrete_sequence=['#3498db', '#2ecc71'],
                 title='Perbandingan Parameter Kesehatan Anda dengan Nilai Normal')
    
    fig.update_layout(height=400, yaxis_title='Nilai')
    st.plotly_chart(fig, use_container_width=True)
    
    with st.expander("ℹ️ Tentang Algoritma Prediksi"):
        st.write("""
        **Algoritma yang Digunakan: K-Nearest Neighbors (KNN)**
        
        Cara Kerja:
        1. Sistem mencari 5 data pasien dalam database yang memiliki kondisi paling mirip dengan Anda
        2. Dari 5 pasien tersebut, dihitung berapa yang pernah mengalami stroke
        3. Hasil perhitungan digunakan untuk menentukan tingkat risiko Anda
        
        Tingkat Akurasi Model: Sekitar 94-95%
        
        Tingkat Kepercayaan Prediksi Anda: {:.1f}%
        """.format(probabilitas_stroke))

st.markdown("---")
st.info("⚠️ **Disclaimer:** Hasil prediksi ini hanya sebagai alat bantu deteksi dini dan bukan pengganti diagnosis medis profesional. Selalu konsultasikan dengan dokter untuk penanganan lebih lanjut.")
st.caption("Sistem Prediksi Risiko Stroke | Dibuat dengan Streamlit & Machine Learning")