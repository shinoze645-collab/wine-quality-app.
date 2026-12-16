# 🍷 Klasifikasi Kualitas Wine (Wine Quality Classification)

Aplikasi web Machine Learning berbasis **Streamlit** untuk tugas UAS Machine Learning.
Memprediksi apakah sebuah wine berkualitas **bagus** (`quality >= 7`) berdasarkan sifat fisikokimianya,
memakai dataset *Wine Quality* (wine merah + putih, Vinho Verde).

## Fitur aplikasi
| Halaman | Isi |
|---|---|
| 📊 Ringkasan & EDA | Ukuran data, duplikat, distribusi target, statistik, histogram/boxplot per fitur, korelasi |
| ⚙️ Preprocessing & Eksperimen Model | Split stratified, `ColumnTransformer`, uji pengaruh skala, eksperimen `max_depth` Decision Tree dan `K` pada K-NN |
| 📈 Evaluasi & Interpretasi | Accuracy/Precision/Recall/F1/ROC-AUC, baseline, confusion matrix, kurva ROC, validasi silang 5-fold, bobot Logistic Regression, feature importance, aturan pohon depth 3 |
| 🔮 Prediksi Interaktif | Atur nilai kimia wine, pilih jenis (`red`/`white`) dan model, lihat probabilitas `is_good = 1` |

## Alur eksperimen
1. Gabungkan `winequality-red.csv` + `winequality-white.csv` (delimiter `;`), tambah kolom `jenis`, hapus duplikat.
2. Target biner `is_good = 1` jika `quality >= 7`; kolom `quality` dihapus.
3. `train_test_split` stratified di awal (`test_size=0.2`, `random_state=42`) → tanpa data leakage.
4. Preprocessing: `RobustScaler` (6 fitur), `StandardScaler` (5 fitur), `OneHotEncoder` (`jenis`), imputasi median/modus.
5. Model: Logistic Regression, K-NN (K=5), Decision Tree (depth=5).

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
