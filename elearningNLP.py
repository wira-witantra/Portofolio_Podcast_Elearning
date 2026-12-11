import streamlit as st
import pandas as pd
import numpy as np
import re
import os
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Portofolio Data Scientist - Evaluasi Podcast E-Learning",
    page_icon="🎧",
    layout="wide"
)

# ==============================================================================
# LOAD DATA & LATIH MODEL OTOMATIS (BEBAS ERROR VERSI JOBLIB/SKLEARN)
# ==============================================================================
@st.cache_resource
def bangun_pipeline_ml():
    # Baca dataset yang tersedia di repositori
    if os.path.exists('Data_MLAI_Terpadu.csv'):
        df = pd.read_csv('Data_MLAI_Terpadu.csv', sep=';')
    else:
        df = pd.read_csv('Data MLAI.csv', sep=';')

    # 1. Pembersihan Data (Unit 6)
    df['MS_KRJ_CLEAN'] = df['MS_KRJ'].apply(lambda x: abs(x) if x < 0 else x)

    likert_map = {
        'Tidak baik': 1, 'Kurang': 2, 'Cukup': 3, 'Baik': 4, 'Sangat baik': 5,
        'Tidak paham': 1, 'Kurang paham': 2, 'Cukup paham': 3, 'Paham': 4, 'Sangat paham': 5,
        'Tidak membantu': 1, 'Kurang membantu': 2, 'Cukup membantu': 3, 'Membantu': 4, 'Sangat membantu': 5,
        'Tidak bagus': 1, 'Kurang bagus': 2, 'Cukup bagus': 3, 'Bagus': 4, 'Sangat bagus': 5,
        'Tidak familiar': 1, 'Kurang familiar': 2, 'Cukup familiar': 3, 'Familiar': 4, 'Sangat familiar': 5,
        'Tidak jelas': 1, 'Kurang jelas': 2, 'Cukup jelas': 3, 'Jelas': 4, 'Sangat jelas': 5,
        'Tidak menarik': 1, 'Kurang menarik': 2, 'Biasa': 3, 'Menarik': 4, 'Sangat menarik': 5
    }

    kolom_likert = [
        'LENGKAP', 'PAHAM', 'MUDAH', 'SISTEMATIKA',
        'GAMBAR', 'AUDIO', 'CAHAYA', 'PLATFORM',
        'MOTIVASI', 'INTONASI', 'MENARIK', 'PODCASTER', 'NAVIGASI'
    ]

    for col in kolom_likert:
        df[col] = df[col].astype(str).str.strip()
        df[col + '_NUM'] = df[col].map(likert_map)

    df['ENJOY'] = df['ENJOY'].astype(str).str.strip()
    df['ENJOY_NUM'] = df['ENJOY'].map({'Tidak': 0, 'Ya': 1})

    # 2. Konstruksi Data & Feature Engineering (Unit 7)
    df['DIMENSI_MATERI'] = df[['LENGKAP_NUM', 'PAHAM_NUM', 'MUDAH_NUM', 'SISTEMATIKA_NUM']].mean(axis=1)
    df['DIMENSI_TEKNIS'] = df[['GAMBAR_NUM', 'AUDIO_NUM', 'CAHAYA_NUM', 'PLATFORM_NUM', 'NAVIGASI_NUM']].mean(axis=1)
    df['DIMENSI_PODCASTER'] = df[['MOTIVASI_NUM', 'INTONASI_NUM', 'MENARIK_NUM', 'PODCASTER_NUM']].mean(axis=1)
    df['TARGET_OPTIMAL'] = (df['NILAI'] >= 80).astype(int)

    # 3. Supervised Learning: Random Forest Classifier (Unit 8 & 9)
    fitur_numerik = [c + '_NUM' for c in kolom_likert] + [
        'ENJOY_NUM', 'MS_KRJ_CLEAN', 'JNS_KEL',
        'DIMENSI_MATERI', 'DIMENSI_TEKNIS', 'DIMENSI_PODCASTER'
    ]
    X = pd.get_dummies(df[fitur_numerik + ['BID_KE']], columns=['BID_KE'], drop_first=True)
    y = df['TARGET_OPTIMAL']

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model_rf = RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_split=5,
        random_state=42, class_weight='balanced'
    )
    model_rf.fit(X_train, y_train)

    # 4. Unsupervised Learning: K-Means Clustering
    fitur_cluster = ['MS_KRJ_CLEAN', 'DIMENSI_MATERI', 'DIMENSI_TEKNIS', 'DIMENSI_PODCASTER', 'NILAI']
    scaler_cluster = StandardScaler()
    X_cluster_scaled = scaler_cluster.fit_transform(df[fitur_cluster])

    model_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df['CLUSTER_ID'] = model_kmeans.fit_predict(X_cluster_scaled)

    urutan_klaster = df.groupby('CLUSTER_ID')['NILAI'].mean().sort_values(ascending=False).index.tolist()
    label_klaster_map = {
        urutan_klaster[0]: 'Segmen 1: Antusias & Capaian Tinggi',
        urutan_klaster[1]: 'Segmen 2: Responsif Moderat',
        urutan_klaster[2]: 'Segmen 3: Kritis / Perlu Pendampingan'
    }
    df['SEGMENTASI'] = df['CLUSTER_ID'].map(label_klaster_map)

    # 5. NLP: Analisis Sentimen Komentar (jika belum ada)
    if 'SENTIMEN' not in df.columns:
        stop_phrases = {'tidak ada', 'tdk ada', 'ga ada', 'gak ada', 'nihil', 'kosong', 'tidak', 'no', 'none'}
        neg_words = ['kurang', 'tidak', 'susah', 'sulit', 'lama', 'bosan', 'mengantuk', 'ngantuk',
                     'kecil', 'putus', 'error', 'gangguan', 'buruk', 'jelek', 'bingung', 'terlalu', 'panjang', 'cepat']
        pos_words = ['baik', 'bagus', 'mantap', 'keren', 'jelas', 'membantu', 'paham', 'menarik',
                     'inspirasi', 'terima kasih', 'makasih', 'sip', 'oke', 'ok', 'lanjut', 'sukses', 'bermanfaat', 'mudah']

        def klasifikasi_sentimen(teks):
            bersih = re.sub(r'[^a-z\s]', ' ', str(teks).lower())
            bersih = re.sub(r'\s+', ' ', bersih).strip()
            if len(bersih) <= 2 or bersih in stop_phrases:
                return 'Tanpa Komentar'
            skor_neg = sum(1 for w in neg_words if w in bersih)
            skor_pos = sum(1 for w in pos_words if w in bersih)
            if skor_neg > skor_pos:
                return 'Kritik / Masukan'
            elif skor_pos > 0:
                return 'Positif / Apresiasi'
            return 'Netral / Umum'

        df['SENTIMEN'] = df['KOMEN'].apply(klasifikasi_sentimen)

    return df, model_rf, list(X.columns), scaler_cluster, model_kmeans, label_klaster_map

df, model_rf, fitur_kolom, scaler_cluster, model_kmeans, label_klaster_map = bangun_pipeline_ml()

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.title("🎧 Evaluasi Efektivitas Media Podcast pada E-Learning")
st.markdown(
    "Portofolio *End-to-End Machine Learning* (Skema Sertifikasi **Ilmuwan Data `DSS.01.00.23`**) "
    "berbasis **4.795 responden** peserta pelatihan."
)

# ==============================================================================
# TAB NAVIGASI TERPADU
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 1. Ringkasan & Efektivitas Podcast",
    "🤖 2. Simulasi Prediksi Kelulusan & Segmen",
    "🎯 3. Segmentasi Peserta (K-Means)",
    "💬 4. Analisis Sentimen Komentar (NLP)"
])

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
