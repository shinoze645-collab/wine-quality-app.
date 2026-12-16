# 🍷 Klasifikasi Kualitas Wine (Wine Quality Classification)

Aplikasi web Machine Learning berbasis **Streamlit** untuk tugas UAS Machine Learning.
Memprediksi apakah sebuah wine berkualitas **bagus** (`quality >= 7`) berdasarkan sifat fisikokimianya,
memakai dataset *Wine Quality* (wine merah + putih, Vinho Verde).

## Halaman aplikasi
| Grup | Halaman | Isi |
|---|---|---|
| Pengantar | Beranda | Ringkasan proyek, KPI, masalah utama, alur website |
| | Tentang Dataset | Latar belakang, struktur fitur, data mentah, distribusi kualitas |
| | Eksplorasi Data (EDA) | 10 masalah kritis EDA: struktur, missing, duplikat, outlier, skewness, korelasi/VIF, kelas, skala, validitas, hubungan target |
| Pengolahan & Model | Preprocessing | Cleaning, sebelum vs sesudah scaling, split stratified, pipeline |
| | Reduksi Dimensi (PCA) | Scree plot, loadings, proyeksi 2D, pipeline PCA + HistGradientBoosting dengan tuning, pembanding tanpa PCA, uji assertion |
| | Teknik Optimasi | SelectKBest + Grid Search 5-fold untuk 3 model |
| | Modelling & Evaluasi | Metrik, CV, confusion matrix, ROC, eksperimen, interpretasi |
| Penerapan | Prediksi Satu Wine | Slider 11 fitur kimia, pilih jenis, model, dan ambang probabilitas |
| | Prediksi Massal (CSV) | Unggah CSV, prediksi semua baris, unduh hasil |
| | Kesimpulan & Saran | Kesimpulan yang dihitung otomatis dari hasil model |

## Alur eksperimen
1. Gabungkan `winequality-red.csv` + `winequality-white.csv` (delimiter `;`), tambah kolom `jenis`, hapus duplikat.
2. Target biner `is_good = 1` jika `quality >= 7`; kolom `quality` dihapus.
3. `train_test_split` stratified di awal (`test_size=0.2`, `random_state=42`) → tanpa data leakage.
4. Preprocessing: `RobustScaler` (6 fitur), `StandardScaler` (5 fitur), `OneHotEncoder` (`jenis`), imputasi median/modus.
5. Model: Logistic Regression, K-NN (K=5), Decision Tree (depth=5).
6. Tambahan: PCA, SelectKBest + GridSearchCV, prediksi massal.

## Struktur proyek
```
.
├── app.py
├── requirements.txt
├── winequality-red.csv
├── winequality-white.csv
├── README.md
└── .streamlit/config.toml   (opsional: tema)
```

## Penyusun
Wisda Indah Sapira (241011403294) dan Pracoyo Tri Setiyo (241011402152)

## Menjalankan secara lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Buat repositori **publik** baru di GitHub, lalu unggah semua file di atas
   (file CSV harus berada di folder yang sama dengan `app.py`).
2. Buka <https://share.streamlit.io> dan login dengan akun GitHub.
3. Klik **Create app** → pilih repositori, branch `main`, dan *Main file path* `app.py`.
4. Klik **Deploy**. Pertama kali, instalasi paket dan pelatihan model memakan waktu sekitar 1 menit;
   selanjutnya cepat berkat `@st.cache_data` / `@st.cache_resource`.
5. Salin URL aplikasi (`https://<nama-app>.streamlit.app`) untuk dikumpulkan.
