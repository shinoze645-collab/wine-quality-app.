"""
Aplikasi Streamlit: Klasifikasi Kualitas Wine (Wine Quality Classification)
UAS Machine Learning

Alur mengikuti notebook referensi (Algoritma_Metrik_Wine.ipynb):
  1. Muat data red + white, tambah kolom `jenis`, gabungkan, hapus duplikat,
     buat target biner `is_good` (quality >= 7), hapus `quality`.
  2. Stratified train_test_split di awal (anti data leakage).
  3. Preprocessing dengan ColumnTransformer.
  4. Tiga pipeline: Logistic Regression, K-NN (K=5), Decision Tree (depth=5).
  5. Evaluasi, confusion matrix, ROC, validasi silang, eksperimen, interpretasi.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend tanpa layar (aman untuk server headless)
import matplotlib.pyplot as plt  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (  # noqa: E402
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, export_text  # noqa: E402

plt.ioff()

# ----------------------------------------------------------------------------
# Konfigurasi halaman & konstanta
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Klasifikasi Kualitas Wine",
    page_icon="🍷",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42

KOLOM_ROBUST = ["fixed acidity", "volatile acidity", "residual sugar",
                "chlorides", "free sulfur dioxide", "sulphates"]
KOLOM_STANDAR = ["citric acid", "total sulfur dioxide", "density", "pH", "alcohol"]
KOLOM_KATEGORI = ["jenis"]
KOLOM_NUMERIK = KOLOM_ROBUST + KOLOM_STANDAR

NAMA_MODEL = ["Logistic Regression", "K-NN (K=5)", "Decision Tree (depth=5)"]
LABEL_KELAS = ["Tidak bagus", "Bagus"]

# Satuan & keterangan singkat tiap fitur (untuk form prediksi)
INFO_FITUR = {
    "fixed acidity": "g/dm³ — asam tartarat (asam tetap)",
    "volatile acidity": "g/dm³ — asam asetat (asam mudah menguap)",
    "citric acid": "g/dm³ — asam sitrat",
    "residual sugar": "g/dm³ — gula sisa",
    "chlorides": "g/dm³ — kadar garam (klorida)",
    "free sulfur dioxide": "mg/dm³ — SO₂ bebas",
    "total sulfur dioxide": "mg/dm³ — SO₂ total",
    "density": "g/cm³ — massa jenis",
    "pH": "tingkat keasaman",
    "sulphates": "g/dm³ — kalium sulfat",
    "alcohol": "% vol — kadar alkohol",
}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Memuat data...")
def muat_data():
    """Langkah 1 notebook: muat, gabung, hapus duplikat, buat target biner.

    Mengembalikan (df_mentah_gabungan, df_bersih_dengan_quality, df_model)
    - df_mentah_gabungan : sebelum drop_duplicates (untuk ringkasan)
    - df_bersih_dengan_quality : setelah drop_duplicates, masih ada `quality`
    - df_model : setelah `is_good` dibuat dan `quality` dihapus
    """
    red = pd.read_csv(BASE_DIR / "winequality-red.csv", sep=";")
    white = pd.read_csv(BASE_DIR / "winequality-white.csv", sep=";")
    red["jenis"] = "red"
    white["jenis"] = "white"
    gabungan = pd.concat([red, white], ignore_index=True)
    bersih = gabungan.drop_duplicates().reset_index(drop=True)

    df = bersih.copy()
    df["is_good"] = (df["quality"] >= 7).astype(int)
    df = df.drop(columns="quality")
    return gabungan, bersih, df


@st.cache_data(show_spinner=False)
def split_data():
    """Langkah 2 notebook: stratified split 80/20 di awal."""
    _, _, df = muat_data()
    X = df.drop(columns=["is_good"])
    y = df["is_good"]
    return train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )


# ----------------------------------------------------------------------------
# Preprocessing & model
# ----------------------------------------------------------------------------
def buat_preprocessor():
    """Preprocessor lengkap: Robust + Standar + One-Hot (Langkah 3)."""
    return ColumnTransformer(
        [
            ("rob", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", RobustScaler())]), KOLOM_ROBUST),
            ("std", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]), KOLOM_STANDAR),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("ohe", OneHotEncoder(handle_unknown="ignore",
                                                    sparse_output=False))]),
             KOLOM_KATEGORI),
        ],
        remainder="drop",
    )


def preprocessor_tanpa_skala():
    """Versi tanpa penskalaan — hanya untuk uji pengaruh skala (Langkah 8)."""
    return ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), KOLOM_ROBUST + KOLOM_STANDAR),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             KOLOM_KATEGORI),
        ],
        remainder="drop",
    )


def buat_model_dict(max_iter_lr=1000):
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=max_iter_lr, random_state=RANDOM_STATE),
        "K-NN (K=5)": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree (depth=5)": DecisionTreeClassifier(
            max_depth=5, class_weight="balanced", random_state=RANDOM_STATE),
    }


@st.cache_resource(show_spinner="Melatih model...")
def latih_pipeline():
    """Langkah 4: latih tiga pipeline pada data latih saja."""
    X_train, _, y_train, _ = split_data()
    pipelines = {
        nama: Pipeline([("prep", buat_preprocessor()), ("model", m)])
        for nama, m in buat_model_dict().items()
    }
    for p in pipelines.values():
        p.fit(X_train, y_train)
    return pipelines


@st.cache_data(show_spinner="Mengevaluasi model...")
def evaluasi():
    """Langkah 5-6: metrik, confusion matrix, dan data kurva ROC pada data uji."""
    pipelines = latih_pipeline()
    _, X_test, _, y_test = split_data()
    baris, cm_dict, roc_dict = [], {}, {}
    for nama, p in pipelines.items():
        pred = p.predict(X_test)
        prob = p.predict_proba(X_test)[:, 1]
        baris.append({
            "Model": nama,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, prob),
        })
        cm_dict[nama] = confusion_matrix(y_test, pred)
        roc_dict[nama] = prob
    tabel = pd.DataFrame(baris).set_index("Model").round(4)
    baseline = float(1 - y_test.mean())
    return tabel, cm_dict, roc_dict, baseline


@st.cache_data(show_spinner="Menjalankan validasi silang (5-fold)...")
def validasi_silang():
    """Langkah 7: StratifiedKFold 5-fold dengan metrik roc_auc pada data latih."""
    pipelines = latih_pipeline()
    X_train, _, y_train, _ = split_data()
    tabel_metrik, *_ = evaluasi()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    baris = []
    for nama, p in pipelines.items():
        skor = cross_val_score(p, X_train, y_train, cv=cv, scoring="roc_auc")
        baris.append({
            "Model": nama,
            "AUC rata-rata CV": skor.mean(),
            "Simpangan baku": skor.std(),
            "AUC data uji": tabel_metrik.loc[nama, "ROC-AUC"],
        })
    return pd.DataFrame(baris).set_index("Model").round(4)


@st.cache_data(show_spinner="Menjalankan uji pengaruh skala...")
def uji_skala():
    """Langkah 8: bandingkan AUC dengan vs tanpa penskalaan fitur."""
    X_train, X_test, y_train, y_test = split_data()
    tabel_metrik, *_ = evaluasi()
    baris = []
    for nama, m in buat_model_dict(max_iter_lr=5000).items():
        p = Pipeline([("prep", preprocessor_tanpa_skala()), ("model", m)])
        p.fit(X_train, y_train)
        auc_tanpa = roc_auc_score(y_test, p.predict_proba(X_test)[:, 1])
        baris.append({
            "Model": nama,
            "AUC dengan skala": tabel_metrik.loc[nama, "ROC-AUC"],
            "AUC tanpa skala": auc_tanpa,
        })
    tabel = pd.DataFrame(baris).set_index("Model")
    tabel["Selisih"] = tabel["AUC tanpa skala"] - tabel["AUC dengan skala"]
    return tabel.round(4)


@st.cache_data(show_spinner="Menjalankan eksperimen max_depth...")
def eksperimen_depth():
    """Langkah 9a: overfitting Decision Tree menurut max_depth."""
    X_train, X_test, y_train, y_test = split_data()
    baris = []
    for d in [2, 3, 5, 8, 12, 20, None]:
        p = Pipeline([
            ("prep", buat_preprocessor()),
            ("model", DecisionTreeClassifier(
                max_depth=d, class_weight="balanced", random_state=RANDOM_STATE)),
        ])
        p.fit(X_train, y_train)
        baris.append({
            "max_depth": "tanpa batas" if d is None else str(d),
            "AUC_latih": roc_auc_score(y_train, p.predict_proba(X_train)[:, 1]),
            "AUC_uji": roc_auc_score(y_test, p.predict_proba(X_test)[:, 1]),
            "F1_uji": f1_score(y_test, p.predict(X_test)),
        })
    return pd.DataFrame(baris).round(4)


@st.cache_data(show_spinner="Menjalankan eksperimen nilai K...")
def eksperimen_k():
    """Langkah 9b: pemilihan K pada K-NN."""
    X_train, X_test, y_train, y_test = split_data()
    baris = []
    for k in [1, 3, 5, 11, 21, 41]:
        p = Pipeline([
            ("prep", buat_preprocessor()),
            ("model", KNeighborsClassifier(n_neighbors=k)),
        ])
        p.fit(X_train, y_train)
        baris.append({
            "K": k,
            "AUC_uji": roc_auc_score(y_test, p.predict_proba(X_test)[:, 1]),
            "Recall_uji": recall_score(y_test, p.predict(X_test)),
        })
    return pd.DataFrame(baris).round(4)


@st.cache_data(show_spinner="Menyusun interpretasi model...")
def interpretasi():
    """Langkah 10: bobot LR, feature importance DT, dan aturan pohon depth 3."""
    pipelines = latih_pipeline()
    X_train, _, y_train, _ = split_data()

    prep = pipelines["Logistic Regression"].named_steps["prep"]
    nama_fitur = [n.split("__")[1] for n in prep.get_feature_names_out()]

    bobot = pd.Series(
        pipelines["Logistic Regression"].named_steps["model"].coef_[0],
        index=nama_fitur,
    ).sort_values(key=abs, ascending=False)

    pohon = pipelines["Decision Tree (depth=5)"].named_steps["model"]
    imp = pd.Series(pohon.feature_importances_, index=nama_fitur).sort_values(
        ascending=False)

    # Pohon tidak terpengaruh skala -> latih pada nilai asli agar mudah dibaca
    prep_asli = preprocessor_tanpa_skala().fit(X_train)
    nama_asli = [n.split("__")[1] for n in prep_asli.get_feature_names_out()]
    pohon3 = DecisionTreeClassifier(
        max_depth=3, class_weight="balanced", random_state=RANDOM_STATE)
    pohon3.fit(prep_asli.transform(X_train), y_train)
    aturan = export_text(pohon3, feature_names=nama_asli)
    return bobot, imp, aturan


# ----------------------------------------------------------------------------
# Helper visualisasi (selalu membuat `fig` eksplisit -> st.pyplot(fig))
# ----------------------------------------------------------------------------
def tampilkan(fig):
    st.pyplot(fig)
    plt.close(fig)


def fig_distribusi_kelas(y):
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    hitung = y.value_counts().sort_index()
    batang = ax.bar(LABEL_KELAS, hitung.values, color=["#9aa5b1", "#8B1E3F"])
    for b in batang:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                f"{int(b.get_height()):,}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Jumlah sampel")
    ax.set_title("Distribusi target (is_good)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def fig_distribusi_quality(bersih):
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    hitung = bersih["quality"].value_counts().sort_index()
    warna = ["#8B1E3F" if q >= 7 else "#9aa5b1" for q in hitung.index]
    ax.bar(hitung.index.astype(str), hitung.values, color=warna)
    ax.set_xlabel("Skor quality asli")
    ax.set_ylabel("Jumlah sampel")
    ax.set_title("Skor quality asli (merah = bagus, ≥ 7)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def fig_histogram(df, kolom):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for kelas, warna, label in [(0, "#9aa5b1", "Tidak bagus"), (1, "#8B1E3F", "Bagus")]:
        ax.hist(df.loc[df["is_good"] == kelas, kolom], bins=30, alpha=0.65,
                color=warna, label=label, density=True)
    ax.set_xlabel(kolom)
    ax.set_ylabel("Kepadatan")
    ax.set_title(f"Distribusi {kolom} menurut kelas")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def fig_boxplot(df, kolom):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    data = [df.loc[df["is_good"] == k, kolom].dropna() for k in (0, 1)]
    bp = ax.boxplot(data, tick_labels=LABEL_KELAS, patch_artist=True)
    for patch, warna in zip(bp["boxes"], ["#9aa5b1", "#8B1E3F"]):
        patch.set_facecolor(warna)
        patch.set_alpha(0.7)
    ax.set_title(f"Boxplot {kolom} menurut kelas")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def fig_korelasi(df):
    kor = df[KOLOM_NUMERIK + ["is_good"]].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(kor.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(kor)))
    ax.set_yticks(range(len(kor)))
    ax.set_xticklabels(kor.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels(kor.columns, fontsize=8)
    for i in range(len(kor)):
        for j in range(len(kor)):
            ax.text(j, i, f"{kor.values[i, j]:.2f}", ha="center", va="center",
                    fontsize=6.5, color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Matriks korelasi (Pearson)")
    fig.tight_layout()
    return fig


def fig_confusion(cm_dict):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for a, (nama, cm) in zip(ax, cm_dict.items()):
        ConfusionMatrixDisplay(cm, display_labels=LABEL_KELAS).plot(
            ax=a, colorbar=False, cmap="Blues")
        a.set_title(nama, fontsize=10)
    fig.tight_layout()
    return fig


def fig_roc(roc_dict, y_test):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for nama, prob in roc_dict.items():
        RocCurveDisplay.from_predictions(y_test, prob, name=nama, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", label="Tebakan acak")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Kurva ROC pada data uji")
    fig.tight_layout()
    return fig


def fig_batang_horizontal(seri, judul, warna="#8B1E3F", signed=False):
    seri = seri.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 0.38 * len(seri) + 1.2))
    if signed:
        warna_batang = ["#8B1E3F" if v > 0 else "#4a6fa5" for v in seri.values]
    else:
        warna_batang = warna
    ax.barh(seri.index, seri.values, color=warna_batang)
    ax.set_title(judul)
    ax.axvline(0, color="black", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def fig_garis_ganda(df, x, kolom_y, judul, xlabel):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for k in kolom_y:
        ax.plot(df[x].astype(str), df[k], marker="o", label=k)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Skor")
    ax.set_title(judul)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Halaman 1: Ringkasan & EDA
# ----------------------------------------------------------------------------
def halaman_eda():
    st.title("🍷 Ringkasan & Exploratory Data Analysis")
    st.markdown(
        "Dataset **Wine Quality** (varian *Vinho Verde* Portugal) berisi hasil uji "
        "fisikokimia wine merah dan wine putih beserta skor kualitas (0–10). "
        "Pada proyek ini skor diubah menjadi **target biner**: "
        "`is_good = 1` jika `quality ≥ 7`, selain itu `0`."
    )

    gabungan, bersih, df = muat_data()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Baris gabungan (red + white)", f"{len(gabungan):,}")
    k2.metric("Setelah hapus duplikat", f"{len(bersih):,}",
              delta=f"-{len(gabungan) - len(bersih):,} duplikat", delta_color="off")
    k3.metric("Jumlah fitur", f"{df.shape[1] - 1}")
    k4.metric("Proporsi wine bagus", f"{df['is_good'].mean() * 100:.1f}%")

    tab_data, tab_target, tab_fitur, tab_kor = st.tabs(
        ["📄 Data", "🎯 Target", "📊 Distribusi Fitur", "🔗 Korelasi"])

    with tab_data:
        st.subheader("Cuplikan data (setelah preprocessing awal)")
        st.dataframe(df.head(20))
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Statistik deskriptif")
            st.dataframe(df[KOLOM_NUMERIK].describe().T.round(3))
        with c2:
            st.subheader("Tipe data & nilai kosong")
            info = pd.DataFrame({
                "Tipe data": df.dtypes.astype(str),
                "Nilai kosong": df.isna().sum(),
            })
            st.dataframe(info)
            st.caption(
                "Jumlah baris per jenis: "
                + ", ".join(f"{k} = {v:,}" for k, v in df["jenis"].value_counts().items()))

    with tab_target:
        c1, c2 = st.columns(2)
        with c1:
            tampilkan(fig_distribusi_quality(bersih))
        with c2:
            tampilkan(fig_distribusi_kelas(df["is_good"]))
        n_bagus = int(df["is_good"].sum())
        st.info(
            f"Kelas **tidak seimbang**: {n_bagus:,} wine bagus "
            f"({n_bagus / len(df) * 100:.1f}%) vs {len(df) - n_bagus:,} tidak bagus. "
            "Karena itu akurasi saja menyesatkan — tebakan 'selalu tidak bagus' sudah "
            "mendapat akurasi tinggi. Metrik Recall, F1, dan ROC-AUC dipakai untuk "
            "penilaian yang adil, dan `class_weight='balanced'` dipakai pada "
            "Logistic Regression dan Decision Tree."
        )
        st.subheader("Proporsi wine bagus per jenis")
        per_jenis = df.groupby("jenis")["is_good"].agg(["count", "sum", "mean"])
        per_jenis.columns = ["Jumlah sampel", "Jumlah wine bagus", "Proporsi bagus"]
        per_jenis["Proporsi bagus"] = (per_jenis["Proporsi bagus"] * 100).round(2)
        per_jenis = per_jenis.rename(columns={"Proporsi bagus": "Proporsi bagus (%)"})
        st.dataframe(per_jenis)

    with tab_fitur:
        kolom = st.selectbox("Pilih fitur", KOLOM_NUMERIK, index=KOLOM_NUMERIK.index("alcohol"))
        c1, c2 = st.columns(2)
        with c1:
            tampilkan(fig_histogram(df, kolom))
        with c2:
            tampilkan(fig_boxplot(df, kolom))
        st.caption(
            f"Rata-rata `{kolom}` — tidak bagus: "
            f"{df.loc[df['is_good'] == 0, kolom].mean():.3f}, "
            f"bagus: {df.loc[df['is_good'] == 1, kolom].mean():.3f}. "
            "Fitur dengan banyak pencilan (mis. `chlorides`, `residual sugar`) "
            "itulah yang dipilih memakai RobustScaler."
        )

    with tab_kor:
        tampilkan(fig_korelasi(df))
        kor_target = (df[KOLOM_NUMERIK + ["is_good"]].corr()["is_good"]
                      .drop("is_good").sort_values(key=abs, ascending=False).round(3))
        st.subheader("Korelasi fitur terhadap `is_good`")
        st.dataframe(kor_target.rename("Korelasi").to_frame())


# ----------------------------------------------------------------------------
# Halaman 2: Preprocessing & Eksperimen Model
# ----------------------------------------------------------------------------
def halaman_preprocessing():
    st.title("⚙️ Preprocessing & Eksperimen Model")

    X_train, X_test, y_train, y_test = split_data()

    st.header("1. Pemisahan data (train-test split)")
    st.markdown(
        "Data dipisah **di awal** (`test_size=0.2`, `random_state=42`, `stratify=y`) "
        "sebelum preprocessing apa pun dipelajari, sehingga tidak terjadi *data leakage*."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Data latih", f"{len(X_train):,}")
    c2.metric("Data uji", f"{len(X_test):,}")
    c3.metric("Wine bagus (latih)", f"{y_train.mean() * 100:.1f}%")
    c4.metric("Wine bagus (uji)", f"{y_test.mean() * 100:.1f}%")

    st.header("2. Preprocessing dengan ColumnTransformer")
    tabel_prep = pd.DataFrame([
        {"Kelompok": "Numerik – robust", "Langkah": "SimpleImputer(median) → RobustScaler",
         "Kolom": ", ".join(KOLOM_ROBUST)},
        {"Kelompok": "Numerik – standar", "Langkah": "SimpleImputer(median) → StandardScaler",
         "Kolom": ", ".join(KOLOM_STANDAR)},
        {"Kelompok": "Kategori", "Langkah": "SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown='ignore')",
         "Kolom": ", ".join(KOLOM_KATEGORI)},
    ])
    st.dataframe(tabel_prep, hide_index=True)
    st.caption(
        "Seluruh transformer di-*fit* hanya pada data latih di dalam `Pipeline`, "
        "lalu diterapkan ke data uji. Tersedia juga `preprocessor_tanpa_skala()` "
        "untuk eksperimen pengaruh penskalaan."
    )

    with st.expander("Lihat hasil transformasi (5 baris data latih)"):
        prep = latih_pipeline()["Logistic Regression"].named_steps["prep"]
        nama = [n.split("__")[1] for n in prep.get_feature_names_out()]
        st.dataframe(pd.DataFrame(prep.transform(X_train.head(5)), columns=nama).round(3))

    st.header("3. Model yang dilatih")
    st.dataframe(pd.DataFrame([
        {"Model": "Logistic Regression",
         "Konfigurasi": "class_weight='balanced', max_iter=1000, random_state=42"},
        {"Model": "K-NN (K=5)", "Konfigurasi": "n_neighbors=5"},
        {"Model": "Decision Tree (depth=5)",
         "Konfigurasi": "max_depth=5, class_weight='balanced', random_state=42"},
    ]), hide_index=True)

    st.header("4. Eksperimen: pengaruh skala fitur")
    st.markdown(
        "Pipeline yang sama dilatih ulang **tanpa** penskalaan fitur numerik, lalu "
        "AUC pada data uji dibandingkan."
    )
    tabel_skala = uji_skala()
    st.dataframe(tabel_skala)
    terbesar = tabel_skala["Selisih"].abs().idxmax()
    st.info(
        f"Selisih AUC terbesar terjadi pada **{terbesar}** "
        f"({tabel_skala.loc[terbesar, 'Selisih']:+.4f}). Model berbasis jarak (K-NN) "
        "dan berbasis gradien (Logistic Regression) sensitif terhadap skala, "
        "sedangkan Decision Tree hanya memakai urutan nilai sehingga hampir tidak terpengaruh."
    )

    st.header("5. Eksperimen: max_depth Decision Tree")
    tabel_depth = eksperimen_depth()
    c1, c2 = st.columns([1, 1])
    with c1:
        st.dataframe(tabel_depth, hide_index=True)
    with c2:
        tampilkan(fig_garis_ganda(tabel_depth, "max_depth",
                                  ["AUC_latih", "AUC_uji", "F1_uji"],
                                  "Decision Tree: skor menurut max_depth", "max_depth"))
    st.info(
        "Semakin dalam pohon, **AUC latih** naik mendekati 1 sementara **AUC uji** "
        "turun atau stagnan — tanda *overfitting* (pohon menghafal data latih)."
    )

    st.header("6. Eksperimen: nilai K pada K-NN")
    tabel_k = eksperimen_k()
    c1, c2 = st.columns([1, 1])
    with c1:
        st.dataframe(tabel_k, hide_index=True)
    with c2:
        tampilkan(fig_garis_ganda(tabel_k, "K", ["AUC_uji", "Recall_uji"],
                                  "K-NN: skor menurut nilai K", "K"))
    st.info(
        "K kecil membuat model peka terhadap derau (variansi tinggi), sedangkan K besar "
        "menghaluskan batas keputusan namun cenderung memprediksi kelas mayoritas "
        "sehingga **Recall** kelas 'bagus' turun."
    )


# ----------------------------------------------------------------------------
# Halaman 3: Evaluasi & Interpretasi
# ----------------------------------------------------------------------------
def halaman_evaluasi():
    st.title("📈 Evaluasi & Interpretasi Model")

    _, _, _, y_test = split_data()
    tabel, cm_dict, roc_dict, baseline = evaluasi()

    st.header("1. Metrik pada data uji")
    st.dataframe(tabel)
    c1, c2, c3 = st.columns(3)
    c1.metric("Baseline akurasi (tebak kelas mayoritas)", f"{baseline:.4f}")
    terbaik_auc = tabel["ROC-AUC"].idxmax()
    c2.metric("ROC-AUC tertinggi", f"{tabel['ROC-AUC'].max():.4f}", terbaik_auc,
              delta_color="off")
    terbaik_f1 = tabel["F1"].idxmax()
    c3.metric("F1 tertinggi", f"{tabel['F1'].max():.4f}", terbaik_f1, delta_color="off")
    st.caption(
        "Baseline = `1 - y_test.mean()`. Model yang berguna harus menunjukkan "
        "Recall/F1/AUC yang baik, bukan sekadar akurasi di atas baseline."
    )

    st.header("2. Confusion Matrix")
    tampilkan(fig_confusion(cm_dict))
    baris = []
    for nama, cm in cm_dict.items():
        tn, fp, fn, tp = cm.ravel()
        baris.append({"Model": nama, "TN": tn, "FP": fp, "FN": fn, "TP": tp})
    st.dataframe(pd.DataFrame(baris).set_index("Model"))
    st.caption("TN: tidak bagus diprediksi tidak bagus · FP: tidak bagus diprediksi bagus · "
               "FN: bagus diprediksi tidak bagus · TP: bagus diprediksi bagus.")

    st.header("3. Kurva ROC")
    c1, _ = st.columns([1, 1])
    with c1:
        tampilkan(fig_roc(roc_dict, y_test))

    st.header("4. Validasi silang (StratifiedKFold, 5 lipatan)")
    st.markdown("Metrik `roc_auc` dihitung pada **data latih** untuk menilai kestabilan model.")
    cv_tabel = validasi_silang()
    st.dataframe(cv_tabel)
    selisih = (cv_tabel["AUC data uji"] - cv_tabel["AUC rata-rata CV"]).abs().max()
    st.caption(
        f"Selisih terbesar antara AUC CV dan AUC data uji: {selisih:.4f}. "
        "Selisih kecil dan simpangan baku kecil menandakan model stabil dan tidak "
        "hanya kebetulan bagus pada satu pembagian data."
    )

    st.header("5. Interpretasi model")
    bobot, imp, aturan = interpretasi()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Bobot Logistic Regression")
        st.caption("Diurutkan menurut nilai absolut terbesar. Positif (merah) menaikkan "
                   "peluang wine bagus; negatif (biru) menurunkannya. Fitur sudah diskalakan "
                   "sehingga bobot dapat dibandingkan.")
        tampilkan(fig_batang_horizontal(bobot, "Bobot (koefisien)", signed=True))
        st.dataframe(bobot.round(3).rename("Bobot").to_frame())
    with c2:
        st.subheader("Feature importance Decision Tree (depth=5)")
        n_top = st.slider("Tampilkan fitur teratas", 3, len(imp), min(6, len(imp)))
        tampilkan(fig_batang_horizontal(imp.head(n_top), "Feature importance"))
        st.dataframe(imp.head(n_top).round(3).rename("Importance").to_frame())

    st.subheader("Aturan pohon kedalaman 3 (satuan asli)")
    st.caption("Pohon dilatih pada nilai asli (tanpa skala) agar ambang batas mudah dibaca manusia.")
    st.code(aturan, language="text")


# ----------------------------------------------------------------------------
# Halaman 4: Prediksi Interaktif
# ----------------------------------------------------------------------------
def _batas_fitur():
    """Rentang slider dan nilai median dari data latih."""
    X_train, *_ = split_data()
    batas = {}
    for k in KOLOM_NUMERIK:
        lo, hi = float(X_train[k].min()), float(X_train[k].max())
        med = float(X_train[k].median())
        langkah = 0.001 if hi - lo < 2 else (0.01 if hi - lo < 20 else 0.1)
        batas[k] = (lo, hi, med, langkah)
    return batas


def _isi_median():
    for k, (_, _, med, _) in _batas_fitur().items():
        st.session_state[f"in_{k}"] = med
    st.session_state["in_jenis"] = "red"
    st.session_state.pop("contoh_info", None)


def _isi_contoh(label_target):
    """Isi form dengan sampel acak dari data uji dengan kelas aktual tertentu."""
    _, X_test, _, y_test = split_data()
    kandidat = X_test[y_test == label_target]
    baris = kandidat.sample(1)
    for k in KOLOM_NUMERIK:
        lo, hi, _, _ = _batas_fitur()[k]
        st.session_state[f"in_{k}"] = float(min(max(baris.iloc[0][k], lo), hi))
    st.session_state["in_jenis"] = str(baris.iloc[0]["jenis"])
    st.session_state["contoh_info"] = LABEL_KELAS[label_target]


def halaman_prediksi():
    st.title("🔮 Prediksi Interaktif: Simulasi Input Wine")
    st.markdown(
        "Atur nilai kimia wine, pilih jenis dan model, lalu lihat **probabilitas "
        "wine berkualitas bagus** (`is_good = 1`, yaitu skor kualitas ≥ 7)."
    )

    pipelines = latih_pipeline()
    batas = _batas_fitur()

    # Inisialisasi nilai awal
    if "in_jenis" not in st.session_state:
        _isi_median()

    b1, b2, b3, _ = st.columns([1, 1.3, 1.3, 2])
    b1.button("↺ Nilai median", on_click=_isi_median, width="stretch")
    b2.button("🎲 Contoh: wine bagus", on_click=_isi_contoh, args=(1,), width="stretch")
    b3.button("🎲 Contoh: tidak bagus", on_click=_isi_contoh, args=(0,), width="stretch")
    if st.session_state.get("contoh_info"):
        st.caption(f"Form diisi dengan sampel acak dari data uji yang kelas aktualnya "
                   f"**{st.session_state['contoh_info']}**.")

    kiri, kanan = st.columns([1.5, 1])

    with kiri:
        c_jenis, c_model = st.columns(2)
        jenis = c_jenis.radio("Jenis wine", ["red", "white"], key="in_jenis",
                              horizontal=True)
        nama_model = c_model.selectbox("Model", NAMA_MODEL, index=0)

        nilai = {}
        kolom_input = st.columns(2)
        for i, k in enumerate(KOLOM_NUMERIK):
            lo, hi, _, langkah = batas[k]
            with kolom_input[i % 2]:
                nilai[k] = st.slider(k, min_value=lo, max_value=hi, step=langkah,
                                     key=f"in_{k}", help=INFO_FITUR[k],
                                     format="%.3f" if langkah < 0.01 else "%.2f")

    # Susun DataFrame dengan urutan kolom sama seperti data latih
    X_train, *_ = split_data()
    x_baru = pd.DataFrame([{**nilai, "jenis": jenis}])[list(X_train.columns)]

    with kanan:
        model = pipelines[nama_model]
        proba = float(model.predict_proba(x_baru)[0, 1])
        kelas = int(model.predict(x_baru)[0])

        st.subheader("Hasil prediksi")
        if kelas == 1:
            st.success(f"**Bagus** (is_good = 1) menurut {nama_model}")
        else:
            st.warning(f"**Tidak bagus** (is_good = 0) menurut {nama_model}")
        st.metric("Probabilitas wine bagus", f"{proba * 100:.1f}%")
        st.progress(min(max(proba, 0.0), 1.0))
        st.caption("Prediksi kelas memakai ambang probabilitas 0,5 (bawaan `predict`).")

        st.subheader("Perbandingan ketiga model")
        baris = []
        for nama, p in pipelines.items():
            pr = float(p.predict_proba(x_baru)[0, 1])
            baris.append({"Model": nama,
                          "P(bagus) %": round(pr * 100, 1),
                          "Prediksi": LABEL_KELAS[int(p.predict(x_baru)[0])]})
        st.dataframe(pd.DataFrame(baris).set_index("Model"))
        st.caption(
            "Ketiga model bisa berbeda pendapat: Logistic Regression dan Decision Tree "
            "memakai `class_weight='balanced'` sehingga lebih 'berani' memprediksi bagus, "
            "sedangkan K-NN cenderung konservatif karena kelas bagus minoritas."
        )

    with st.expander("Lihat data input yang dikirim ke model"):
        st.dataframe(x_baru, hide_index=True)

    st.caption("⚠️ Aplikasi ini untuk keperluan pembelajaran; hasil prediksi bukan "
               "pengganti penilaian ahli (sommelier).")


# ----------------------------------------------------------------------------
# Navigasi
# ----------------------------------------------------------------------------
HALAMAN = {
    "📊 Ringkasan & EDA": halaman_eda,
    "⚙️ Preprocessing & Eksperimen Model": halaman_preprocessing,
    "📈 Evaluasi & Interpretasi": halaman_evaluasi,
    "🔮 Prediksi Interaktif": halaman_prediksi,
}


PENYUSUN = [
    ("Wisda Indah Sapira", "241011403294"),
    ("Pracoyo Tri Setiyo", "24101402152"),
]


def banner():
    """Banner gradien di bagian atas + keterangan penyusun."""
    st.markdown(
        """
        <div style="background:linear-gradient(90deg,#8B1E3F 0%,#6a2c91 100%);
                    padding:18px 24px;border-radius:16px;color:white;
                    font-size:1.1rem;font-weight:600;line-height:1.5;">
            Klasifikasi Kualitas Wine: EDA, Preprocessing, dan Modelling
            (Logistic Regression, K-NN, Decision Tree) pada dataset Wine Quality
            merah &amp; putih
        </div>
        """,
        unsafe_allow_html=True,
    )
    daftar = " dan ".join(f"**{n}** ({nim})" for n, nim in PENYUSUN)
    st.caption(f"Disusun oleh: {daftar}")


def main():
    with st.sidebar:
        st.title("🍷 Wine Quality")
        pilihan = st.radio("Navigasi", list(HALAMAN.keys()), label_visibility="collapsed")
        st.divider()
        st.caption(
            "Tugas UAS Machine Learning\n\n"
            "Klasifikasi Kualitas Wine - Dataset Wine Quality"
        )
        st.markdown("**Disusun oleh**")
        for nama, nim in PENYUSUN:
            st.markdown(f"{nama}  \n({nim})")
        st.divider()
        st.caption(
            "Target: `is_good` = 1 jika quality ≥ 7.\n\n"
            "Model: Logistic Regression, K-NN (K=5), Decision Tree (depth=5)."
        )
    banner()
    HALAMAN[pilihan]()


main()
