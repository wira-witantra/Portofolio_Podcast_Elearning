import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# ==============================================================================
# KONFIGURASI HALAMAN & LOAD MODEL
# ==============================================================================
st.set_page_config(
    page_title="Portofolio Data Scientist - Evaluasi Podcast E-Learning",
    page_icon="🎧",
    layout="wide"
)

@st.cache_resource
def load_data_dan_model():
    artefak = joblib.load('model_podcast_terpadu.joblib')
    df = pd.read_csv('Data_MLAI_Terpadu.csv', sep=';')
    return artefak, df

artefak, df = load_data_dan_model()
model_rf = artefak['model_rf']
fitur_kolom = artefak['fitur_kolom']
scaler_cluster = artefak['scaler_cluster']
model_kmeans = artefak['model_kmeans']
label_klaster_map = artefak['label_klaster_map']

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.title("🎧 Evaluasi Efektivitas Media Podcast pada E-Learning")
st.markdown(
    "Portofolio *End-to-End Machine Learning*"
    "untuk pelatihan dalam bentuk e-learning."
)

# ==============================================================================
# TAB NAVIGASI TERPADU (SEMUA ANALISIS DALAM SATU LAYAR)
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 1. Ringkasan & Efektivitas Podcast",
    "🤖 2. Simulasi Prediksi Kelulusan & Segmen",
    "🎯 3. Segmentasi Peserta (K-Means)",
    "💬 4. Analisis Sentimen Komentar (NLP)"
])

# ==============================================================================
# TAB 1: RINGKASAN & EFEKTIVITAS PODCAST
# ==============================================================================
with tab1:
    st.subheader("Ringkasan Metrik Utama E-Learning")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Responden", f"{len(df):,} Peserta")
    c2.metric("Rata-rata Nilai Akhir", f"{df['NILAI'].mean():.2f}")
    c3.metric("Menikmati Podcast (ENJOY)", f"{(df['ENJOY'] == 'Ya').mean() * 100:.1f}%")
    c4.metric("Paham / Sangat Paham", f"{df['PAHAM'].isin(['Paham', 'Sangat paham']).mean() * 100:.1f}%")

    st.divider()
    col_kiri, col_kanan = st.columns(2)

    with col_kiri:
        st.subheader("Bukti Efektivitas: Tingkat Pemahaman vs Rata-rata Nilai")
        urutan_paham = ['Tidak paham', 'Kurang paham', 'Cukup paham', 'Paham', 'Sangat paham']
        avg_paham = df.groupby('PAHAM')['NILAI'].mean().reindex(urutan_paham).reset_index()
        fig1 = px.bar(
            avg_paham, x='PAHAM', y='NILAI', text_auto='.1f',
            color='NILAI', color_continuous_scale='Blues',
            labels={'PAHAM': 'Tingkat Pemahaman Podcast', 'NILAI': 'Rata-rata Nilai'}
        )
        st.plotly_chart(fig1, use_container_width=True)

    with col_kanan:
        st.subheader("Top 10 Faktor Penentu Nilai (Feature Importance)")
        imp_df = pd.DataFrame({
            'Fitur': fitur_kolom,
            'Importance': model_rf.feature_importances_
        }).sort_values('Importance', ascending=False).head(10)
        fig2 = px.bar(
            imp_df, x='Importance', y='Fitur', orientation='h',
            color='Importance', color_continuous_scale='Teal'
        )
        fig2.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig2, use_container_width=True)

# ==============================================================================
# TAB 2: SIMULASI PREDIKSI KELULUSAN & PENENTUAN SEGMEN OTOMATIS
# ==============================================================================
with tab2:
    st.subheader("🤖 Simulasi Prediksi Kelulusan Optimal (Nilai >= 80) & Profil Segmen")
    st.write("Isi profil peserta dan skor penilaian kualitas podcast di bawah ini untuk menjalankan prediksi **Random Forest** dan **K-Means Clustering** sekaligus.")

    with st.form("form_simulasi_terpadu"):
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.markdown("**A. Profil Peserta**")
            jns_kel = st.selectbox("Jenis Kelamin", [1, 2], format_func=lambda x: "Laki-laki (1)" if x == 1 else "Perempuan (2)")
            ms_krj = st.slider("Masa Kerja (Tahun)", 0, 38, 12)
            bid_ke = st.selectbox("Bidang Pekerjaan", sorted(df['BID_KE'].unique()))
            enjoy = st.radio("Menikmati Konten Podcast?", ["Ya", "Tidak"], horizontal=True)

        with col_b:
            st.markdown("**B. Dimensi Materi (Skala 1 - 5)**")
            lengkap = st.slider("Kelengkapan Materi (LENGKAP)", 1, 5, 4)
            paham = st.slider("Tingkat Pemahaman (PAHAM)", 1, 5, 4)
            mudah = st.slider("Kemudahan Kompetensi (MUDAH)", 1, 5, 4)
            sistematika = st.slider("Sistematika Materi (SISTEMATIKA)", 1, 5, 4)

        with col_c:
            st.markdown("**C. Teknis & Pembawaan (Skala 1 - 5)**")
            gambar = st.slider("Kualitas Gambar", 1, 5, 4)
            audio = st.slider("Kualitas Audio", 1, 5, 4)
            cahaya = st.slider("Kualitas Pencahayaan", 1, 5, 4)
            platform = st.slider("Familiaritas Platform KMS", 1, 5, 4)
            navigasi = st.slider("Kemudahan Navigasi", 1, 5, 4)
            motivasi = st.slider("Menambah Motivasi", 1, 5, 4)
            intonasi = st.slider("Kualitas Intonasi", 1, 5, 4)
            menarik = st.slider("Menarik & Menyenangkan", 1, 5, 4)
            podcaster = st.slider("Pembawaan Podcaster", 1, 5, 4)

        tombol_prediksi = st.form_submit_button("🚀 Jalankan Prediksi & Analisis Segmen")

    if tombol_prediksi:
        dim_materi = np.mean([lengkap, paham, mudah, sistematika])
        dim_teknis = np.mean([gambar, audio, cahaya, platform, navigasi])
        dim_podcaster = np.mean([motivasi, intonasi, menarik, podcaster])

        # 1. Prediksi Supervised (Random Forest)
        input_dict = {col: 0 for col in fitur_kolom}
        input_dict.update({
            'LENGKAP_NUM': lengkap, 'PAHAM_NUM': paham, 'MUDAH_NUM': mudah, 'SISTEMATIKA_NUM': sistematika,
            'GAMBAR_NUM': gambar, 'AUDIO_NUM': audio, 'CAHAYA_NUM': cahaya, 'PLATFORM_NUM': platform,
            'MOTIVASI_NUM': motivasi, 'INTONASI_NUM': intonasi, 'MENARIK_NUM': menarik,
            'PODCASTER_NUM': podcaster, 'NAVIGASI_NUM': navigasi,
            'ENJOY_NUM': 1 if enjoy == "Ya" else 0,
            'MS_KRJ_CLEAN': ms_krj, 'JNS_KEL': jns_kel,
            'DIMENSI_MATERI': dim_materi,
            'DIMENSI_TEKNIS': dim_teknis,
            'DIMENSI_PODCASTER': dim_podcaster
        })
        bid_col = f"BID_KE_{bid_ke}"
        if bid_col in input_dict:
            input_dict[bid_col] = 1

        X_in = pd.DataFrame([input_dict])[fitur_kolom]
        prob_optimal = model_rf.predict_proba(X_in)[0][1]
        estimasi_nilai = 85.0 if prob_optimal >= 0.5 else 70.0

        # 2. Prediksi Segmen K-Means
        X_clust_in = scaler_cluster.transform([[ms_krj, dim_materi, dim_teknis, dim_podcaster, estimasi_nilai]])
        cluster_id = model_kmeans.predict(X_clust_in)[0]
        nama_segmen = label_klaster_map[cluster_id]

        st.divider()
        res1, res2 = st.columns(2)
        with res1:
            if prob_optimal >= 0.5:
                st.success(f"**Status Prediksi: LULUS OPTIMAL (Nilai >= 80)**\n\nProbabilitas Capaian Optimal: **{prob_optimal * 100:.1f}%**")
            else:
                st.warning(f"**Status Prediksi: PERLU PENDAMPINGAN (Nilai < 80)**\n\nProbabilitas Capaian Optimal: **{prob_optimal * 100:.1f}%**")
        with res2:
            st.info(f"**Persona Peserta (K-Means Clustering):**\n\n**{nama_segmen}**\n\n*(Skor Materi: {dim_materi:.2f} | Teknis: {dim_teknis:.2f} | Podcaster: {dim_podcaster:.2f})*")

# ==============================================================================
# TAB 3: SEGMENTASI PESERTA (K-MEANS CLUSTERING)
# ==============================================================================
with tab3:
    st.subheader("🎯 Profil 3 Segmen Peserta E-Learning (K-Means Clustering)")
    ringkasan_segmen = df.groupby('SEGMENTASI').agg(
        Jumlah_Peserta=('ID', 'count'),
        Rata_Masa_Kerja=('MS_KRJ_CLEAN', 'mean'),
        Skor_Materi=('DIMENSI_MATERI', 'mean'),
        Skor_Teknis=('DIMENSI_TEKNIS', 'mean'),
        Skor_Podcaster=('DIMENSI_PODCASTER', 'mean'),
        Rata_Nilai=('NILAI', 'mean')
    ).reset_index()

    st.dataframe(ringkasan_segmen.style.format({
        'Rata_Masa_Kerja': '{:.1f} tahun',
        'Skor_Materi': '{:.2f} / 5',
        'Skor_Teknis': '{:.2f} / 5',
        'Skor_Podcaster': '{:.2f} / 5',
        'Rata_Nilai': '{:.2f}'
    }), use_container_width=True)

    c_seg1, c_seg2 = st.columns(2)
    with c_seg1:
        fig_pie = px.pie(ringkasan_segmen, names='SEGMENTASI', values='Jumlah_Peserta',
                         title="Proporsi Jumlah Peserta per Segmen", hole=0.4)
        st.plotly_chart(fig_pie, use_container_width=True)

    with c_seg2:
        fig_scatter = px.scatter(
            df.sample(min(1000, len(df)), random_state=42),
            x='DIMENSI_MATERI', y='NILAI', color='SEGMENTASI',
            title="Peta Sebaran Skor Materi vs Nilai Akhir per Segmen",
            opacity=0.7
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

# ==============================================================================
# TAB 4: ANALISIS SENTIMEN KOMENTAR (NLP)
# ==============================================================================
with tab4:
    st.subheader("💬 Analisis Sentimen & Ekstraksi Masukan Peserta (NLP)")
    sent_df = df['SENTIMEN'].value_counts().reset_index()
    sent_df.columns = ['Kategori_Sentimen', 'Jumlah']

    c_nlp1, c_nlp2 = st.columns([1, 2])
    with c_nlp1:
        fig_sent = px.bar(
            sent_df, x='Kategori_Sentimen', y='Jumlah', text_auto=True,
            color='Kategori_Sentimen', title="Distribusi Sentimen Komentar"
        )
        st.plotly_chart(fig_sent, use_container_width=True)

    with c_nlp2:
        pilihan = st.selectbox(
            "Pilih Kategori Komentar untuk Ditampilkan:",
            ['Kritik / Masukan', 'Positif / Apresiasi', 'Netral / Umum']
        )
        df_komen = df[df['SENTIMEN'] == pilihan][['ID', 'NM_PROV', 'BID_KE', 'NILAI', 'KOMEN']]
        st.write(f"Ditemukan **{len(df_komen)}** komentar dalam kategori **{pilihan}**:")
        st.dataframe(df_komen.head(100), use_container_width=True)