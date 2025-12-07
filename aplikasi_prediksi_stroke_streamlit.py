import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

st.set_page_config(page_title="Aplikasi Prediksi Stroke", page_icon="🏥", layout="wide")

@st.cache_resource
def load_model():
    model = joblib.load('model_knn.pkl')
    scaler = joblib.load('scaler.pkl')
    label_encoders = joblib.load('encoder.pkl')
    features = joblib.load('fitur.pkl')
    return model, scaler, label_encoders, features

try:
    model, scaler, label_encoders, features = load_model()
except:
    st.error("Gagal memuat model. Pastikan file model_knn.pkl, scaler.pkl, encoder.pkl, dan fitur.pkl ada di direktori yang sama dengan aplikasi ini.")
    st.stop()

st.title("🏥 Aplikasi Prediksi Stroke")
st.write("Aplikasi untuk memprediksi risiko stroke berdasarkan data kesehatan pasien.")
st.markdown("---")

st.sidebar.title("Input Data Pasien")

jenis_kelamin = st.sidebar.selectbox("Jenis Kelamin", ["Male", "Female"])
umur = st.sidebar.slider("Umur", 0, 100, 50)
status_nikah = st.sidebar.selectbox("Status Pernikahan", ["Yes", "No"])
pekerjaan = st.sidebar.selectbox("Pekerjaan", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
tempat_tinggal = st.sidebar.selectbox("Tempat Tinggal", ["Urban", "Rural"])

st.sidebar.markdown("### Kondisi Kesehatan")
hipertensi = st.sidebar.radio("Hipertensi", ["Tidak", "Ya"])
jantung = st.sidebar.radio("Penyakit Jantung", ["Tidak", "Ya"])
bmi = st.sidebar.number_input("BMI", 10.0, 60.0, 25.0, 0.5)
gula_darah = st.sidebar.number_input("Gula Darah (mg/dL)", 50.0, 300.0, 100.0, 5.0)
merokok = st.sidebar.selectbox("Status Merokok", ["never smoked", "formerly smoked", "smokes", "Unknown"])

st.subheader("Data yang Diinput")
kol1, kol2, kol3 = st.columns(3)

with kol1:
    st.write("**Jenis Kelamin:**", jenis_kelamin)
    st.write("**Umur:**", umur, "tahun")
    st.write("**Status Pernikahan:**", status_nikah)
    st.write("**Pekerjaan:**", pekerjaan)

with kol2:
    st.write("**Tempat Tinggal:**", tempat_tinggal)
    st.write("**Hipertensi:**", hipertensi)
    st.write("**Penyakit Jantung:**", jantung)

with kol3:
    st.write("**BMI:**", bmi)
    st.write("**Gula Darah:**", gula_darah, "mg/dL")
    st.write("**Merokok:**", merokok)

st.markdown("---")

if st.button("🔍 Prediksi Sekarang", type="primary"):
    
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
    
    input_df = pd.DataFrame([input_data])
    
    for col in label_encoders:
        if col in input_df.columns:
            input_df[col] = label_encoders[col].transform(input_df[col])
    
    input_df = input_df[features]
    input_scaled = scaler.transform(input_df)
    
    prediction = model.predict(input_scaled)[0]
    prediction_proba = model.predict_proba(input_scaled)[0]
    stroke_probability = prediction_proba[1] * 100
    
    if stroke_probability < 33:
        risk_level = "RENDAH"
        risk_color = "#2ecc71"
        risk_emoji = "✅"
    elif stroke_probability < 67:
        risk_level = "SEDANG"
        risk_color = "#f39c12"
        risk_emoji = "⚠️"
    else:
        risk_level = "TINGGI"
        risk_color = "#e74c3c"
        risk_emoji = "🚨"
    
    st.markdown("---")
    st.header("Hasil Prediksi")
    
    st.markdown(f"""
    <div style='padding: 20px; border-radius: 10px; background-color: {risk_color}20; border: 3px solid {risk_color}; text-align: center;'>
        <h2 style='color: {risk_color}; margin: 0;'>{risk_emoji} Risiko Stroke: {risk_level}</h2>
        <h3 style='margin-top: 10px;'>Probabilitas: {stroke_probability:.1f}%</h3>
    </div>
    """, unsafe_allow_html=True)
    
    st.write("")
    
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=stroke_probability,
        title={'text': "Persentase Risiko"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': risk_color},
            'steps': [
                {'range': [0, 33], 'color': "#d5f4e6"},
                {'range': [33, 67], 'color': "#fef5e7"},
                {'range': [67, 100], 'color': "#fadbd8"}
            ]
        }
    ))
    fig_gauge.update_layout(height=300)
    st.plotly_chart(fig_gauge, use_container_width=True)
    
    st.subheader("Analisis Faktor Risiko")
    
    risk_factors = []
    if umur > 60:
        risk_factors.append(f"Umur {umur} tahun termasuk kelompok risiko tinggi")
    if nilai_hipertensi == 1:
        risk_factors.append("Memiliki hipertensi")
    if nilai_jantung == 1:
        risk_factors.append("Memiliki riwayat penyakit jantung")
    if bmi >= 30:
        risk_factors.append(f"BMI {bmi:.1f} menunjukkan obesitas")
    if gula_darah >= 126:
        risk_factors.append(f"Kadar gula darah {gula_darah:.0f} mg/dL termasuk tinggi")
    if merokok == "smokes":
        risk_factors.append("Masih aktif merokok")
    
    if risk_factors:
        for factor in risk_factors:
            st.warning("⚠️ " + factor)
    else:
        st.success("✅ Tidak ada faktor risiko utama yang terdeteksi")
    
    st.markdown("---")
    
    st.subheader("Rekomendasi")
    
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.markdown("**Anjuran:**")
        if risk_level == "TINGGI":
            st.error("• Segera periksa ke dokter")
            st.error("• Rutin cek tekanan darah")
            st.error("• Kontrol gula darah")
        elif risk_level == "SEDANG":
            st.warning("• Konsultasi ke dokter dalam 2 minggu")
            st.warning("• Cek kesehatan berkala")
        else:
            st.success("• Pertahankan pola hidup sehat")
            st.success("• Cek kesehatan rutin")
        
        st.write("")
        st.write("• Olahraga teratur minimal 30 menit/hari")
        st.write("• Konsumsi makanan sehat dan bergizi")
        st.write("• Istirahat cukup")
    
    with col_right:
        st.markdown("**Hindari:**")
        st.write("• Merokok dan konsumsi alkohol")
        st.write("• Makanan tinggi garam dan lemak")
        st.write("• Stress berlebihan")
        st.write("• Kurang tidur")
        st.write("• Jarang bergerak/olahraga")
    
    st.markdown("---")
    
    st.subheader("Perbandingan dengan Nilai Normal")
    
    fig_comparison = go.Figure()
    params = ['Umur', 'BMI', 'Gula Darah']
    user_values = [umur, bmi, gula_darah]
    normal_values = [45, 24, 95]
    
    fig_comparison.add_trace(go.Bar(name='Anda', x=params, y=user_values, marker_color='#3498db'))
    fig_comparison.add_trace(go.Bar(name='Normal', x=params, y=normal_values, marker_color='#2ecc71'))
    fig_comparison.update_layout(barmode='group', height=350)
    
    st.plotly_chart(fig_comparison, use_container_width=True)
    
    with st.expander("Cara Kerja Sistem Prediksi"):
        st.write(f"""
        Sistem ini menggunakan algoritma K-Nearest Neighbors (KNN) untuk memprediksi risiko stroke.
        
        Cara kerja:
        - Model mencari 5 data pasien dengan kondisi paling mirip dengan Anda
        - Dari 5 data tersebut, dihitung berapa yang mengalami stroke
        - Hasilnya digunakan untuk menentukan tingkat risiko Anda
        
        Tingkat kepercayaan prediksi: {stroke_probability:.1f}%
        """)

st.markdown("---")
st.info("⚠️ **Catatan:** Hasil prediksi ini bukan diagnosis medis. Konsultasikan dengan dokter untuk penanganan lebih lanjut.")
st.caption("Aplikasi Prediksi Risiko Stroke - 2024")