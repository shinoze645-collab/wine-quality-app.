"""
Aplikasi Streamlit: Klasifikasi Kualitas Wine (Wine Quality Classification)
UAS Machine Learning

Alur mengikuti notebook referensi (Algoritma_Metrik_Wine.ipynb), dilengkapi
EDA mendalam, PCA, teknik optimasi (SelectKBest + GridSearchCV), prediksi satu
wine, prediksi massal CSV, serta kesimpulan yang dihitung langsung dari data.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend tanpa layar (aman untuk server headless)
import matplotlib.pyplot as plt  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.feature_selection import SelectKBest, f_classif  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (  # noqa: E402
    GridSearchCV,
    RandomizedSearchCV,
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
# Konfigurasi halaman, gaya, dan konstanta
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Klasifikasi Kualitas Wine", page_icon="🍷", layout="wide")

AKSEN = "#8B1E3F"
ABU = "#9aa5b1"

st.markdown(
    f"""
    <style>
    [data-testid="stMetric"] {{
        background: rgba(128,128,128,.08);
        border-left: 4px solid {AKSEN};
        border-radius: 10px;
        padding: 14px 18px;
    }}
    .kartu {{
        background: rgba(128,128,128,.08);
        border-left: 4px solid {AKSEN};
        border-radius: 10px;
        padding: 14px 18px;
        height: 100%;
        line-height: 1.55;
    }}
    .kartu .tag {{
        font-size: .72rem; letter-spacing: .08em; font-weight: 700;
        text-transform: uppercase; opacity: .7; margin-bottom: 4px;
    }}
    .banner {{
        background: linear-gradient(90deg, {AKSEN} 0%, #6a2c91 100%);
        padding: 20px 26px; border-radius: 16px; color: white;
        font-size: 1.15rem; font-weight: 600; line-height: 1.5;
    }}
    </style>
    """,
    unsafe_allow_html=True,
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

PENYUSUN = [
    ("Wisda Indah Sapira", "241011403294"),
    ("Pracoyo Tri Setiyo", "241011402152"),
]

INFO_FITUR = {
    "fixed acidity": ("g/dm³", "Asam tetap (terutama asam tartarat); memberi rasa asam yang stabil"),
    "volatile acidity": ("g/dm³", "Asam mudah menguap (asam asetat); terlalu tinggi berbau cuka"),
    "citric acid": ("g/dm³", "Asam sitrat; menambah kesegaran"),
    "residual sugar": ("g/dm³", "Gula sisa setelah fermentasi"),
    "chlorides": ("g/dm³", "Kadar garam (klorida)"),
    "free sulfur dioxide": ("mg/dm³", "SO₂ bebas; pengawet yang masih aktif"),
    "total sulfur dioxide": ("mg/dm³", "SO₂ total (bebas + terikat)"),
    "density": ("g/cm³", "Massa jenis; dipengaruhi alkohol dan gula"),
    "pH": ("-", "Tingkat keasaman (makin rendah makin asam)"),
    "sulphates": ("g/dm³", "Kalium sulfat; aditif antimikroba"),
    "alcohol": ("% vol", "Kadar alkohol"),
}


def fmt(x, d=0):
    """Format angka gaya Indonesia: 1.234,56"""
    s = f"{x:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Memuat data...")
def muat_data():
    """Muat red + white, tambah `jenis`, gabung, hapus duplikat, buat target biner.

    Mengembalikan (gabungan_mentah, bersih_dengan_quality, df_model, n_red, n_white)
    """
    red = pd.read_csv(BASE_DIR / "winequality-red.csv", sep=";")
    white = pd.read_csv(BASE_DIR / "winequality-white.csv", sep=";")
    n_red, n_white = len(red), len(white)
    red["jenis"] = "red"
    white["jenis"] = "white"
    gabungan = pd.concat([red, white], ignore_index=True)
    bersih = gabungan.drop_duplicates().reset_index(drop=True)
    df = bersih.copy()
    df["is_good"] = (df["quality"] >= 7).astype(int)
    df = df.drop(columns="quality")
    return gabungan, bersih, df, n_red, n_white


@st.cache_data(show_spinner=False)
def split_data():
    """Stratified split 80/20 di awal (anti data leakage)."""
    df = muat_data()[2]
    X = df.drop(columns=["is_good"])
    y = df["is_good"]
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)


@st.cache_data(show_spinner=False)
def audit_data():
    """Statistik kualitas data untuk halaman Beranda, EDA, dan Modelling."""
    gabungan, bersih, df, _, _ = muat_data()
    X = df[KOLOM_NUMERIK]
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    mask_outlier = (X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)
    skew = X.skew().sort_values(key=abs, ascending=False)
    kor = X.corr()
    pasangan = []
    for i, a in enumerate(KOLOM_NUMERIK):
        for b in KOLOM_NUMERIK[i + 1:]:
            r = kor.loc[a, b]
            if abs(r) > 0.7:
                pasangan.append({"Fitur A": a, "Fitur B": b, "Korelasi": round(r, 3)})
    pasangan = pd.DataFrame(pasangan, columns=["Fitur A", "Fitur B", "Korelasi"])
    vif = pd.Series(np.diag(np.linalg.inv(kor.values)), index=KOLOM_NUMERIK
                    ).sort_values(ascending=False).round(2)
    n_bagus = int(df["is_good"].sum())
    return {
        "n_gabungan": len(gabungan),
        "n_bersih": len(bersih),
        "n_duplikat": int(gabungan.duplicated().sum()),
        "missing": int(df.isna().sum().sum()),
        "negatif": int((X < 0).any(axis=1).sum()),
        "pct_nol": float((X == 0).sum().sum() / X.size * 100),
        "n_outlier_baris": int(mask_outlier.any(axis=1).sum()),
        "outlier_per_fitur": mask_outlier.sum().sort_values(ascending=False),
        "skew": skew,
        "n_miring": int((skew.abs() > 1).sum()),
        "pasangan": pasangan,
        "vif": vif,
        "n_vif": int((vif > 10).sum()),
        "disparitas": float(X.std().max() / X.std().min()),
        "n_bagus": n_bagus,
        "n_tidak": len(df) - n_bagus,
        "rasio": (len(df) - n_bagus) / n_bagus,
    }


# ----------------------------------------------------------------------------
# Preprocessing & model
# ----------------------------------------------------------------------------
def buat_preprocessor():
    """Preprocessor lengkap: Robust + Standar + One-Hot."""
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
    """Versi tanpa penskalaan, hanya untuk uji pengaruh skala."""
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
    X_train, _, y_train, _ = split_data()
    pipelines = {n: Pipeline([("prep", buat_preprocessor()), ("model", m)])
                 for n, m in buat_model_dict().items()}
    for p in pipelines.values():
        p.fit(X_train, y_train)
    return pipelines


@st.cache_data(show_spinner="Mengevaluasi model...")
def evaluasi():
    """Metrik, confusion matrix, dan probabilitas pada data uji."""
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
    return tabel, cm_dict, roc_dict, float(1 - y_test.mean())


@st.cache_data(show_spinner="Menjalankan validasi silang (5-fold)...")
def validasi_silang():
    pipelines = latih_pipeline()
    X_train, _, y_train, _ = split_data()
    tabel_metrik = evaluasi()[0]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    baris = []
    for nama, p in pipelines.items():
        skor = cross_val_score(p, X_train, y_train, cv=cv, scoring="roc_auc")
        baris.append({"Model": nama, "AUC rata-rata CV": skor.mean(),
                      "Simpangan baku": skor.std(),
                      "AUC data uji": tabel_metrik.loc[nama, "ROC-AUC"]})
    return pd.DataFrame(baris).set_index("Model").round(4)


@st.cache_data(show_spinner="Menjalankan uji pengaruh skala...")
def uji_skala():
    X_train, X_test, y_train, y_test = split_data()
    tabel_metrik = evaluasi()[0]
    baris = []
    for nama, m in buat_model_dict(max_iter_lr=5000).items():
        p = Pipeline([("prep", preprocessor_tanpa_skala()), ("model", m)])
        p.fit(X_train, y_train)
        auc_tanpa = roc_auc_score(y_test, p.predict_proba(X_test)[:, 1])
        baris.append({"Model": nama, "AUC dengan skala": tabel_metrik.loc[nama, "ROC-AUC"],
                      "AUC tanpa skala": auc_tanpa})
    tabel = pd.DataFrame(baris).set_index("Model")
    tabel["Selisih"] = tabel["AUC tanpa skala"] - tabel["AUC dengan skala"]
    return tabel.round(4)


@st.cache_data(show_spinner="Menjalankan eksperimen max_depth...")
def eksperimen_depth():
    X_train, X_test, y_train, y_test = split_data()
    baris = []
    for d in [2, 3, 5, 8, 12, 20, None]:
        p = Pipeline([("prep", buat_preprocessor()),
                      ("model", DecisionTreeClassifier(
                          max_depth=d, class_weight="balanced", random_state=RANDOM_STATE))])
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
    X_train, X_test, y_train, y_test = split_data()
    baris = []
    for k in [1, 3, 5, 11, 21, 41]:
        p = Pipeline([("prep", buat_preprocessor()),
                      ("model", KNeighborsClassifier(n_neighbors=k))])
        p.fit(X_train, y_train)
        baris.append({"K": k,
                      "AUC_uji": roc_auc_score(y_test, p.predict_proba(X_test)[:, 1]),
                      "Recall_uji": recall_score(y_test, p.predict(X_test))})
    return pd.DataFrame(baris).round(4)


@st.cache_data(show_spinner="Menyusun interpretasi model...")
def interpretasi():
    pipelines = latih_pipeline()
    X_train, _, y_train, _ = split_data()
    prep = pipelines["Logistic Regression"].named_steps["prep"]
    nama_fitur = [n.split("__")[1] for n in prep.get_feature_names_out()]
    bobot = pd.Series(pipelines["Logistic Regression"].named_steps["model"].coef_[0],
                      index=nama_fitur).sort_values(key=abs, ascending=False)
    pohon = pipelines["Decision Tree (depth=5)"].named_steps["model"]
    imp = pd.Series(pohon.feature_importances_, index=nama_fitur).sort_values(ascending=False)
    prep_asli = preprocessor_tanpa_skala().fit(X_train)
    nama_asli = [n.split("__")[1] for n in prep_asli.get_feature_names_out()]
    pohon3 = DecisionTreeClassifier(max_depth=3, class_weight="balanced",
                                    random_state=RANDOM_STATE)
    pohon3.fit(prep_asli.transform(X_train), y_train)
    return bobot, imp, export_text(pohon3, feature_names=nama_asli)


# ---- PCA -------------------------------------------------------------------
@st.cache_data(show_spinner="Menghitung PCA...")
def analisis_pca(target_varians):
    X_train, _, y_train, _ = split_data()
    prep = buat_preprocessor().fit(X_train)
    Z = prep.transform(X_train)
    nama = [n.split("__")[1] for n in prep.get_feature_names_out()]
    pca = PCA(random_state=RANDOM_STATE).fit(Z)
    kumulatif = np.cumsum(pca.explained_variance_ratio_)
    n_komp = int(np.argmax(kumulatif >= target_varians) + 1)
    proj = pca.transform(Z)[:, :2]
    loadings = pd.DataFrame(pca.components_[:3].T, index=nama,
                            columns=["PC1", "PC2", "PC3"]).round(3)
    return {
        "n_asli": Z.shape[1], "n_komp": n_komp,
        "rasio": pca.explained_variance_ratio_, "kumulatif": kumulatif,
        "var_terjaga": float(kumulatif[n_komp - 1]),
        "proj": proj, "y": y_train.values, "loadings": loadings,
    }


@st.cache_data(show_spinner="Membandingkan model dengan dan tanpa PCA...")
def perbandingan_pca(target_varians):
    X_train, X_test, y_train, y_test = split_data()
    dasar = evaluasi()[0]
    baris = []
    for nama, m in buat_model_dict().items():
        p = Pipeline([("prep", buat_preprocessor()),
                      ("pca", PCA(n_components=target_varians, random_state=RANDOM_STATE)),
                      ("model", m)])
        p.fit(X_train, y_train)
        prob = p.predict_proba(X_test)[:, 1]
        baris.append({
            "Model": nama,
            "AUC tanpa PCA": dasar.loc[nama, "ROC-AUC"],
            "AUC dengan PCA": roc_auc_score(y_test, prob),
            "Recall tanpa PCA": dasar.loc[nama, "Recall"],
            "Recall dengan PCA": recall_score(y_test, p.predict(X_test)),
        })
    tabel = pd.DataFrame(baris).set_index("Model").round(4)
    tabel["Selisih AUC"] = (tabel["AUC dengan PCA"] - tabel["AUC tanpa PCA"]).round(4)
    return tabel


@st.cache_resource(show_spinner="Menjalankan RandomizedSearchCV (PCA + HistGradientBoosting)...")
def pipeline_pca_hgb():
    """Pipeline end-to-end: preprocessor -> PCA -> HistGradientBoosting, dengan tuning,
    pembanding tanpa PCA, dan uji kriteria keberhasilan (assertion)."""
    X_train, X_test, y_train, y_test = split_data()
    pipe = Pipeline([
        ("prep", buat_preprocessor()),
        ("pca", PCA(n_components=0.95, random_state=RANDOM_STATE)),
        ("model", HistGradientBoostingClassifier(class_weight="balanced",
                                                  random_state=RANDOM_STATE)),
    ])
    dist = {
        "pca__n_components": [0.85, 0.90, 0.95],
        "model__max_depth": [3, 4, 5],
        "model__max_iter": [50, 100],
        "model__learning_rate": [0.03, 0.1],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(pipe, dist, n_iter=4, scoring="roc_auc", cv=cv,
                                random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(X_train, y_train)
    best, bp = search.best_estimator_, search.best_params_

    tanpa = Pipeline([
        ("prep", buat_preprocessor()),
        ("model", HistGradientBoostingClassifier(
            class_weight="balanced", max_depth=bp["model__max_depth"],
            max_iter=bp["model__max_iter"], learning_rate=bp["model__learning_rate"],
            random_state=RANDOM_STATE)),
    ]).fit(X_train, y_train)

    def ringkas(model):
        prob = model.predict_proba(X_test)[:, 1]
        pred = model.predict(X_test)
        return {"ROC-AUC": roc_auc_score(y_test, prob), "Accuracy": accuracy_score(y_test, pred),
                "Precision (bagus)": precision_score(y_test, pred, zero_division=0),
                "Recall (bagus)": recall_score(y_test, pred), "F1 (bagus)": f1_score(y_test, pred)}

    banding = pd.DataFrame({"Dengan PCA": ringkas(best), "Tanpa PCA": ringkas(tanpa)}).T.round(4)

    # --- uji kriteria keberhasilan (5 assertion) ---
    Xtr = best.named_steps["prep"].transform(X_train)
    Xte = best.named_steps["prep"].transform(X_test)
    blok = Xtr[:, len(KOLOM_ROBUST):len(KOLOM_ROBUST) + len(KOLOM_STANDAR)]
    asing = X_test.head(3).copy()
    asing["jenis"] = "rose"
    try:
        hasil_asing = best.predict(asing)
        lulus5, detil5 = True, f"prediksi berhasil {[int(v) for v in hasil_asing]}"
    except Exception as e:  # pragma: no cover
        lulus5, detil5 = False, str(e)[:60]
    cek = [
        ("1. Tanpa NaN / inf", bool(not np.isnan(Xtr).any() and np.isfinite(Xtr).all()), "matriks hasil preprocessing"),
        ("2. Tipe data numerik", bool(np.issubdtype(Xtr.dtype, np.number)), str(Xtr.dtype)),
        ("3. Jumlah kolom latih = uji", Xtr.shape[1] == Xte.shape[1], f"{Xtr.shape[1]} = {Xte.shape[1]}"),
        ("4. Kolom StandardScaler terpusat di 0 dan std ≈ 1",
         bool(np.all(np.abs(blok.mean(axis=0)) < 0.1) and np.all(np.abs(blok.std(axis=0) - 1) < 0.1)),
         f"|mean| maks = {np.abs(blok.mean(axis=0)).max():.4f}"),
        ("5. Kategori asing ('rose') tidak membuat error", lulus5, detil5),
    ]
    asersi = pd.DataFrame([{"Uji": n, "Detail": d, "Status": "Lulus" if ok else "Gagal"}
                           for n, ok, d in cek])
    laporan = pd.DataFrame(classification_report(
        y_test, best.predict(X_test), target_names=LABEL_KELAS, output_dict=True)).T.round(2)
    return {"params": bp, "cv": float(search.best_score_), "banding": banding,
            "asersi": asersi, "laporan": laporan,
            "n_komp": int(best.named_steps["pca"].n_components_)}


# ---- Optimasi (SelectKBest + GridSearchCV) ----------------------------------
@st.cache_resource(show_spinner="Menjalankan Grid Search (sekitar 1 menit saat pertama kali)...")
def jalankan_optimasi():
    X_train, X_test, y_train, y_test = split_data()
    dasar = evaluasi()[0]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    konfigurasi = {
        "Logistic Regression": (
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE),
            {"model__C": [0.01, 0.1, 1, 10]}),
        "K-NN": (
            KNeighborsClassifier(),
            {"model__n_neighbors": [5, 11, 21, 31], "model__weights": ["uniform", "distance"]}),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {"model__max_depth": [3, 4, 5, 6, 8], "model__min_samples_leaf": [1, 5, 10, 20]}),
    }
    padanan = {"Logistic Regression": "Logistic Regression",
               "K-NN": "K-NN (K=5)", "Decision Tree": "Decision Tree (depth=5)"}
    k_grid = [5, 8, 11, 13]
    hasil, param_baris, tabel_baris, fitur_baris = {}, [], [], []
    for nama, (model, grid) in konfigurasi.items():
        pipe = Pipeline([("prep", buat_preprocessor()),
                         ("sel", SelectKBest(f_classif)),
                         ("model", model)])
        gs = GridSearchCV(pipe, {"sel__k": k_grid, **grid}, scoring="roc_auc",
                          cv=cv, n_jobs=-1)
        gs.fit(X_train, y_train)
        hasil[nama + " (optimasi)"] = gs.best_estimator_

        prob = gs.best_estimator_.predict_proba(X_test)[:, 1]
        pred = gs.best_estimator_.predict(X_test)
        d = dasar.loc[padanan[nama]]
        n_kombinasi = int(np.prod([len(v) for v in {"sel__k": k_grid, **grid}.values()]))
        tabel_baris.append({
            "Model": nama,
            "AUC sebelum": d["ROC-AUC"], "AUC sesudah": roc_auc_score(y_test, prob),
            "Recall sebelum": d["Recall"], "Recall sesudah": recall_score(y_test, pred),
            "F1 sebelum": d["F1"], "F1 sesudah": f1_score(y_test, pred),
            "AUC CV terbaik": gs.best_score_,
        })
        param_baris.append({
            "Model": nama, "Kombinasi": n_kombinasi, "Total pelatihan (x5 fold)": n_kombinasi * 5,
            "Parameter terbaik": ", ".join(
                f"{k.split('__')[1]}={v}" for k, v in gs.best_params_.items()),
        })
        prep = gs.best_estimator_.named_steps["prep"]
        mask = gs.best_estimator_.named_steps["sel"].get_support()
        nama_fit = np.array([n.split("__")[1] for n in prep.get_feature_names_out()])
        fitur_baris.append({"Model": nama, "k fitur": int(mask.sum()),
                            "Fitur terpilih": ", ".join(nama_fit[mask])})
    tabel = pd.DataFrame(tabel_baris).set_index("Model").round(4)
    tabel["Selisih AUC"] = (tabel["AUC sesudah"] - tabel["AUC sebelum"]).round(4)
    return hasil, tabel, pd.DataFrame(param_baris), pd.DataFrame(fitur_baris)


def semua_model():
    """Gabungan 3 model dasar + 3 model hasil optimasi."""
    return {**latih_pipeline(), **jalankan_optimasi()[0]}


# ----------------------------------------------------------------------------
# Helper UI & visualisasi
# ----------------------------------------------------------------------------
def tampilkan(fig):
    st.pyplot(fig)
    plt.close(fig)


def kartu(tag, isi):
    st.markdown(f'<div class="kartu"><div class="tag">{tag}</div>{isi}</div>',
                unsafe_allow_html=True)


def header(judul, subjudul=None):
    st.title(judul)
    if subjudul:
        st.caption(subjudul)


def fig_distribusi_kelas(y):
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    hitung = y.value_counts().sort_index()
    batang = ax.bar(LABEL_KELAS, hitung.values, color=[ABU, AKSEN])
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
    warna = [AKSEN if q >= 7 else ABU for q in hitung.index]
    ax.bar(hitung.index.astype(str), hitung.values, color=warna)
    ax.set_xlabel("Skor quality asli")
    ax.set_ylabel("Jumlah sampel")
    ax.set_title("Skor quality asli (merah = bagus, ≥ 7)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def fig_histogram(df, kolom):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for kelas, warna, label in [(0, ABU, "Tidak bagus"), (1, AKSEN, "Bagus")]:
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
    for patch, warna in zip(bp["boxes"], [ABU, AKSEN]):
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
            ax.text(j, i, f"{kor.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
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


def fig_batang_horizontal(seri, judul, signed=False):
    seri = seri.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 0.38 * len(seri) + 1.2))
    warna = ([AKSEN if v > 0 else "#4a6fa5" for v in seri.values] if signed else AKSEN)
    ax.barh(seri.index, seri.values, color=warna)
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


def fig_before_after(sebelum, sesudah, kolom):
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
    for a, data, judul in zip(ax, (sebelum, sesudah), ("Sebelum scaling", "Sesudah scaling")):
        bp = a.boxplot(data, vert=False, patch_artist=True, widths=0.5)
        bp["boxes"][0].set_facecolor(AKSEN)
        bp["boxes"][0].set_alpha(0.7)
        a.set_title(f"{judul}\n{kolom}", fontsize=9)
        a.set_yticks([])
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def fig_scree(pca_res, target):
    r = pca_res["rasio"]
    kum = pca_res["kumulatif"]
    x = np.arange(1, len(r) + 1)
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    ax.bar(x, r, color=ABU, label="Varians per komponen")
    ax.plot(x, kum, "o-", color=AKSEN, label="Varians kumulatif")
    ax.axhline(target, color="black", ls="--", lw=1)
    ax.axvline(pca_res["n_komp"], color="black", ls=":", lw=1)
    ax.set_xlabel("Komponen utama")
    ax.set_ylabel("Proporsi varians")
    ax.set_title("Scree plot dan varians kumulatif")
    ax.set_xticks(x)
    ax.legend(fontsize=8, loc="center right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def fig_proyeksi(pca_res):
    p, y = pca_res["proj"], pca_res["y"]
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for kelas, warna, label in [(0, ABU, "Tidak bagus"), (1, AKSEN, "Bagus")]:
        ax.scatter(p[y == kelas, 0], p[y == kelas, 1], s=8, alpha=0.45,
                   color=warna, label=label)
    ax.set_xlabel(f"PC1 ({pca_res['rasio'][0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca_res['rasio'][1] * 100:.1f}%)")
    tot = (pca_res["rasio"][0] + pca_res["rasio"][1]) * 100
    ax.set_title(f"Proyeksi 2D data latih ({tot:.1f}% varians)")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# HALAMAN: Beranda
# ----------------------------------------------------------------------------
def halaman_beranda():
    a = audit_data()
    st.markdown(
        '<div class="banner">Klasifikasi Kualitas Wine: EDA, PCA, Optimasi, dan Modelling '
        'pada dataset Wine Quality (Vinho Verde): wine bagus (quality ≥ 7) vs tidak bagus</div>',
        unsafe_allow_html=True)
    daftar = " dan ".join(f"**{n}** ({nim})" for n, nim in PENYUSUN)
    st.caption(f"Disusun oleh: {daftar}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sampel wine", fmt(a["n_bersih"]))
    c2.metric("Fitur numerik", f"{len(KOLOM_NUMERIK)}")
    c3.metric("Missing value", fmt(a["missing"]))
    c4.metric("Rasio tidak bagus : bagus", f"{fmt(a['rasio'], 2)} : 1")

    st.header("Tentang proyek")
    st.markdown(
        "Website ini merangkum seluruh pengerjaan Machine Learning pada dataset Wine Quality: "
        "pengenalan data, pembersihan data, EDA, reduksi dimensi dengan PCA, teknik optimasi "
        "(seleksi fitur dan Grid Search), perbandingan tiga algoritma (Logistic Regression, "
        "K-NN, Decision Tree), hingga evaluasi dengan metrik yang sesuai. "
        "Semua angka pada halaman dihitung langsung dari `winequality-red.csv` dan "
        "`winequality-white.csv`, bukan sekadar disalin.")
    kartu("Masalah utama",
          f"Hanya <b>{a['n_bagus'] / a['n_bersih'] * 100:.1f}%</b> wine yang tergolong bagus, "
          f"sehingga menebak \"tidak bagus\" untuk semua wine saja sudah akurat "
          f"<b>{(1 - a['n_bagus'] / a['n_bersih']) * 100:.1f}%</b>. Karena itu "
          "<b>recall, F1, dan ROC-AUC kelas bagus</b> menjadi metrik utama, bukan accuracy saja.")

    st.header("Alur website")
    alur = [
        ("1. Dataset", "Latar belakang, struktur fitur, dan distribusi skor kualitas."),
        ("2. EDA", "Kualitas data, distribusi fitur, outlier, korelasi, dan VIF."),
        ("3. Preprocessing", "Cleaning, scaling, split stratified, dan pipeline."),
        ("4. PCA", "Reduksi dimensi dan pengaruhnya pada model."),
        ("5. Optimasi", "SelectKBest dan Grid Search 5-fold."),
        ("6. Modelling", "Tiga algoritma, metrik, CV, eksperimen, interpretasi."),
        ("7. Prediksi", "Simulasi satu wine dan prediksi massal lewat CSV."),
        ("8. Kesimpulan", "Temuan utama dan saran pengembangan."),
    ]
    for baris in (alur[:4], alur[4:]):
        cols = st.columns(4)
        for col, (judul, isi) in zip(cols, baris):
            with col:
                kartu(judul, isi)
        st.write("")


# ----------------------------------------------------------------------------
# HALAMAN: Tentang Dataset
# ----------------------------------------------------------------------------
def halaman_dataset():
    header("Tentang Dataset", "Wine Quality (Vinho Verde, Portugal), UCI Machine Learning Repository")
    gabungan, bersih, df, n_red, n_white = muat_data()
    a = audit_data()

    t1, t2, t3, t4 = st.tabs(["Latar belakang", "Struktur fitur", "Data mentah",
                              "Distribusi kualitas"])
    with t1:
        c1, c2, c3 = st.columns(3)
        with c1:
            kartu("Latar belakang",
                  f"Dataset berisi hasil uji fisikokimia <b>{fmt(n_red + n_white)}</b> wine "
                  f"Vinho Verde: <b>{fmt(n_red)}</b> wine merah dan <b>{fmt(n_white)}</b> wine "
                  "putih. Setiap wine memiliki 11 ukuran kimia dan skor kualitas (0–10) "
                  "dari penguji.")
        with c2:
            kartu("Masalah",
                  "Menentukan apakah sebuah wine <b>bagus</b> (quality ≥ 7) atau tidak dari "
                  "11 sifat kimia dan jenis wine. Kelas tidak seimbang: wine bagus adalah "
                  "kelas minoritas.")
        with c3:
            kartu("Tujuan",
                  "Membandingkan algoritma klasifikasi pada data yang sudah bersih, lalu "
                  "memilih yang terbaik dengan metrik yang sesuai: recall kelas bagus, "
                  "F1-Score, dan ROC-AUC.")
        st.write("")
        st.markdown("**Pertanyaan utama:** algoritma mana yang paling andal mengenali wine "
                    "berkualitas bagus dari sifat kimianya?")
        st.caption("Sumber data: P. Cortez, A. Cerdeira, F. Almeida, T. Matos, J. Reis (2009). "
                   "*Modeling wine preferences by data mining from physicochemical properties.* "
                   "Decision Support Systems. Dataset: UCI Machine Learning Repository.")

    with t2:
        baris = [{"Fitur": k, "Satuan": v[0], "Keterangan": v[1],
                  "Penskalaan": "RobustScaler" if k in KOLOM_ROBUST else "StandardScaler"}
                 for k, v in INFO_FITUR.items()]
        baris.append({"Fitur": "jenis", "Satuan": "-", "Keterangan": "Jenis wine: red atau white (kategori)",
                      "Penskalaan": "OneHotEncoder"})
        st.dataframe(pd.DataFrame(baris), hide_index=True)
        st.markdown("**Target:** `quality` (skor 3–9) diubah menjadi `is_good` = 1 bila "
                    "`quality ≥ 7`, selain itu 0. Kolom `quality` dibuang setelahnya agar tidak "
                    "bocor ke model.")

    with t3:
        c1, c2, c3 = st.columns(3)
        c1.metric("Wine merah", fmt(n_red))
        c2.metric("Wine putih", fmt(n_white))
        c3.metric("Total gabungan", fmt(a["n_gabungan"]))
        st.dataframe(gabungan.sample(15, random_state=1).reset_index(drop=True))
        st.caption("Cuplikan acak 15 baris dari data gabungan (sebelum menghapus duplikat).")

    with t4:
        c1, c2 = st.columns(2)
        with c1:
            tampilkan(fig_distribusi_quality(bersih))
        with c2:
            tampilkan(fig_distribusi_kelas(df["is_good"]))
        hitung = bersih["quality"].value_counts().sort_index()
        tabel = pd.DataFrame({"Skor quality": hitung.index, "Jumlah": hitung.values,
                              "Persen": (hitung.values / len(bersih) * 100).round(2)})
        st.dataframe(tabel, hide_index=True)


# ----------------------------------------------------------------------------
# HALAMAN: EDA
# ----------------------------------------------------------------------------

KOLOM_MIRING_LOG = ["residual sugar", "chlorides", "free sulfur dioxide", "sulphates"]


def _fig_boxplot_grid(df):
    fig, ax = plt.subplots(3, 4, figsize=(12, 7))
    for a_, c in zip(ax.ravel(), KOLOM_NUMERIK):
        bp = a_.boxplot(df[c], patch_artist=True)
        bp["boxes"][0].set_facecolor("#9ecae1")
        a_.set_title(c, fontsize=9)
        a_.set_xticks([])
    ax.ravel()[-1].axis("off")
    fig.tight_layout()
    return fig


def _fig_skew_log(df):
    fig, ax = plt.subplots(2, 4, figsize=(12, 5))
    for i, c in enumerate(KOLOM_MIRING_LOG):
        ax[0, i].hist(df[c], bins=30, color="#6baed6")
        ax[0, i].set_title(f"{c} (asli)", fontsize=9)
        ax[1, i].hist(np.log1p(df[c]), bins=30, color="#74c476")
        ax[1, i].set_title(f"{c} (log1p)", fontsize=9)
    fig.tight_layout()
    return fig


def halaman_eda():
    header("Eksplorasi Data (EDA)", "Sepuluh masalah kritis EDA pada dataset Wine Quality (red + white)")
    gabungan, bersih, df, n_red, n_white = muat_data()
    a = audit_data()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Data kosong (missing)", fmt(a["missing"]))
    c2.metric("Baris duplikat", fmt(a["n_duplikat"]),
              help="Baris persis sama pada data gabungan; dihapus dengan drop_duplicates.")
    c3.metric("Baris mengandung outlier (IQR)", fmt(a["n_outlier_baris"]))
    c4.metric("Fitur sangat miring (|skew| > 1)", f"{a['n_miring']} dari {len(KOLOM_NUMERIK)}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fitur dengan VIF > 10", f"{a['n_vif']} dari {len(KOLOM_NUMERIK)}")
    c2.metric("Disparitas skala (std)", f"{fmt(a['disparitas'])}x")
    c3.metric("Rasio tidak bagus : bagus", f"{fmt(a['rasio'], 2)} : 1")
    c4.metric("Anomali fisik (nilai negatif)", fmt(a["negatif"]))
    st.caption("Pemeriksaan 1–3 dilakukan pada data gabungan mentah; pemeriksaan 4–10 pada data "
               f"bersih ({fmt(a['n_bersih'])} baris, duplikat sudah dihapus).")

    t = st.tabs(["1 Struktur", "2 Missing & nol", "3 Duplikat", "4 Outlier", "5 Skewness",
                 "6 Korelasi & VIF", "7 Kelas", "8 Skala", "9 Validitas", "10 Target & jenis"])
    b = bersih

    with t[0]:
        st.markdown("Struktur dan tipe data: tipe yang salah (mis. angka terbaca teks) akan "
                    "merusak seluruh analisis berikutnya.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Wine merah", fmt(n_red))
        c2.metric("Wine putih", fmt(n_white))
        c3.metric("Gabungan", f"{fmt(len(gabungan))} × {gabungan.shape[1]}")
        tipe = pd.DataFrame({"Tipe data": gabungan.dtypes.astype(str),
                             "Tidak kosong": gabungan.notna().sum()})
        st.dataframe(tipe)
        st.subheader("Statistik deskriptif (data gabungan)")
        st.dataframe(gabungan[KOLOM_NUMERIK + ["quality"]].describe().T.round(3))
        st.info("Rentang tiap fitur sangat berbeda: `total sulfur dioxide` bernilai hingga ratusan, "
                "sedangkan `density` hanya bergerak di sekitar 0,99. `residual sugar` memiliki "
                "maksimum jauh di atas median, tanda adanya nilai ekstrem.")

    with t[1]:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Missing value per kolom")
            st.dataframe(gabungan.isna().sum().rename("Missing").to_frame())
        with c2:
            st.subheader("Jumlah nilai 0 pada fitur")
            nol = (gabungan[KOLOM_NUMERIK] == 0).sum()
            nol = nol[nol > 0]
            st.dataframe(nol.rename("Jumlah nol").to_frame() if len(nol) else
                         pd.DataFrame({"Jumlah nol": []}))
        st.info("Tidak ada missing value. Nilai nol hanya muncul pada `citric acid`; asam sitrat "
                "memang bisa tidak ditambahkan pada sebagian wine, sehingga nol dianggap nilai asli "
                "dan tidak diimputasi. Pipeline tetap memasang imputer agar siap menerima data "
                "yang tidak lengkap.")

    with t[2]:
        baris = []
        for nama, d in [("red", gabungan[gabungan["jenis"] == "red"]),
                        ("white", gabungan[gabungan["jenis"] == "white"])]:
            n = int(d.drop(columns="jenis").duplicated().sum())
            baris.append({"Data": nama, "Baris": len(d), "Duplikat": n,
                          "Persen (%)": round(n / len(d) * 100, 1)})
        n_all = a["n_duplikat"]
        baris.append({"Data": "gabungan", "Baris": len(gabungan), "Duplikat": n_all,
                      "Persen (%)": round(n_all / len(gabungan) * 100, 1)})
        st.dataframe(pd.DataFrame(baris), hide_index=True)
        n_tanpa_jenis = int(gabungan.drop(columns="jenis").duplicated().sum())
        st.info(f"Duplikat berbahaya karena salinan satu baris bisa jatuh ke data latih sekaligus "
                f"data uji sehingga performa tampak lebih baik dari kenyataan. Setelah dihapus "
                f"tersisa {fmt(a['n_bersih'])} baris. Bila kolom `jenis` diabaikan terhitung "
                f"{fmt(n_tanpa_jenis)} baris berulang; selisih {n_tanpa_jenis - n_all} baris adalah "
                "pasangan identik yang muncul di wine merah dan putih, yang tidak dihapus karena "
                "jenisnya berbeda.")

    with t[3]:
        out = a["outlier_per_fitur"]
        tabel = pd.DataFrame({"Jumlah outlier": out, "Persen (%)": (out / len(b) * 100).round(1)})
        c1, c2 = st.columns([1, 2])
        with c1:
            st.dataframe(tabel)
        with c2:
            tampilkan(_fig_boxplot_grid(b))
        st.info("Outlier **tidak dihapus**: nilai-nilai itu masih masuk akal secara kimiawi dan "
                "sebagian muncul karena wine merah dan putih berkarakter berbeda. Pilihan yang "
                "lebih aman adalah penskalaan robust dan model yang tahan pencilan seperti pohon keputusan.")

    with t[4]:
        sk = a["skew"]
        log_sk = np.log1p(b[KOLOM_MIRING_LOG]).skew()
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Skewness per fitur")
            st.dataframe(sk.round(2).rename("Skewness").to_frame())
        with c2:
            st.subheader("Sebelum vs sesudah log1p")
            st.dataframe(pd.DataFrame({"Sebelum": sk[KOLOM_MIRING_LOG].round(2),
                                       "Sesudah log1p": log_sk.round(2)}))
        tampilkan(_fig_skew_log(b))
        st.info(f"Fitur paling miring adalah `{sk.index[0]}` (skewness {sk.iloc[0]:.2f}). "
                "Transformasi log1p memperbaiki sebagian fitur, tetapi ekor panjang `chlorides` "
                "tidak teratasi hanya dengan log1p. Satu jenis transformasi tidak otomatis cocok "
                "untuk semua fitur, sehingga fitur miring ditangani RobustScaler di dalam pipeline.")

    with t[5]:
        tampilkan(fig_korelasi(df))
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Pasangan fitur |r| > 0,7")
            if len(a["pasangan"]):
                st.dataframe(a["pasangan"], hide_index=True)
            else:
                st.write("Tidak ada pasangan dengan |r| > 0,7.")
        with c2:
            st.subheader("VIF per fitur")
            st.dataframe(a["vif"].rename("VIF").to_frame())
        st.info("VIF mengukur seberapa besar sebuah fitur dapat dijelaskan fitur lain; **VIF > 10** "
                f"menandakan multikolinearitas serius. {a['n_vif']} fitur melewati batas "
                f"({', '.join(a['vif'][a['vif'] > 10].index) or '-'}), masuk akal karena kerapatan "
                "cairan ditentukan oleh gula dan alkohol. Model linear sebaiknya berhati-hati, "
                "sedangkan model berbasis pohon relatif tidak terganggu.")

    with t[6]:
        c1, c2 = st.columns(2)
        with c1:
            tampilkan(fig_distribusi_quality(b))
        with c2:
            tampilkan(fig_distribusi_kelas(df["is_good"]))
        hitung = b["quality"].value_counts().sort_index()
        st.dataframe(pd.DataFrame({"Skor quality": hitung.index, "Jumlah": hitung.values,
                                   "Persen": (hitung.values / len(b) * 100).round(1)}),
                     hide_index=True)
        st.info(f"Setelah label biner (quality ≥ 7), hanya {a['n_bagus'] / a['n_bersih'] * 100:.1f}% "
                f"data berkelas bagus. Menebak \"tidak bagus\" terus sudah akurat "
                f"{(1 - a['n_bagus'] / a['n_bersih']) * 100:.1f}%, sehingga data dibagi stratified, "
                "kelas diberi bobot, dan evaluasi memakai recall, F1, dan ROC-AUC.")

    with t[7]:
        skala = b[KOLOM_NUMERIK].agg(["min", "max", "mean", "std"]).T.round(4)
        st.dataframe(skala)
        z = (b[KOLOM_NUMERIK] - b[KOLOM_NUMERIK].mean()) / b[KOLOM_NUMERIK].std(ddof=0)
        st.subheader("Setelah standardisasi (contoh)")
        st.dataframe(pd.DataFrame({"mean": z.mean().round(3), "std": z.std(ddof=0).round(3)}))
        st.info("Perbedaan skala sangat jauh. Setelah standardisasi semua fitur bermean 0 dan std 1. "
                "Di sini scaler dihitung pada seluruh data hanya untuk memperlihatkan efeknya; pada "
                "pemodelan sebenarnya scaler dilatih pada **data latih saja** di dalam Pipeline "
                "agar tidak terjadi kebocoran informasi.")

    with t[8]:
        cek = {
            "free SO₂ > total SO₂": int((b["free sulfur dioxide"] > b["total sulfur dioxide"]).sum()),
            "pH di luar 2,5 – 4,5": int((~b["pH"].between(2.5, 4.5)).sum()),
            "alkohol di luar 5 – 20": int((~b["alcohol"].between(5, 20)).sum()),
            "nilai negatif pada fitur": int((b[KOLOM_NUMERIK] < 0).sum().sum()),
            "quality di luar 0 – 10": int((~b["quality"].between(0, 10)).sum()),
            "citric acid > fixed acidity": int((b["citric acid"] > b["fixed acidity"]).sum()),
        }
        st.dataframe(pd.DataFrame({"Aturan validitas": list(cek), "Baris melanggar": list(cek.values())}),
                     hide_index=True)
        st.subheader("Baris dengan density > 1,01")
        st.dataframe(b[b["density"] > 1.01][["density", "residual sugar", "alcohol", "jenis"]])
        st.info("Tidak ada baris yang melanggar aturan domain. Baris ber-density sangat tinggi "
                "konsisten dengan residual sugar yang sangat tinggi (gula menaikkan kerapatan), "
                "sehingga bukan salah input, tetapi tetap titik ekstrem yang perlu diwaspadai pada model linear.")

    with t[9]:
        kor_q = b[KOLOM_NUMERIK + ["quality"]].corr()["quality"].drop("quality")
        kor_g = df[KOLOM_NUMERIK + ["is_good"]].corr()["is_good"].drop("is_good")
        kor = pd.DataFrame({"Korelasi dengan quality": kor_q.round(3),
                            "Korelasi dengan is_good": kor_g.round(3)})
        st.dataframe(kor.sort_values("Korelasi dengan quality", key=abs, ascending=False))
        st.subheader("Rata-rata fitur menurut jenis wine")
        st.dataframe(b.groupby("jenis")[KOLOM_NUMERIK + ["quality"]].mean().T.round(3))
        fig, ax = plt.subplots(figsize=(6, 3.6))
        skor = sorted(b["quality"].unique())
        bp = ax.boxplot([b.loc[b["quality"] == q, "alcohol"] for q in skor],
                        tick_labels=[str(q) for q in skor], patch_artist=True)
        for box in bp["boxes"]:
            box.set_facecolor("#9ecae1")
        ax.set_xlabel("quality")
        ax.set_ylabel("alcohol")
        ax.set_title("Kadar alcohol menurut skor quality")
        fig.tight_layout()
        tampilkan(fig)
        st.subheader("Distribusi fitur menurut kelas (bagus vs tidak bagus)")
        kolom = st.selectbox("Pilih fitur", KOLOM_NUMERIK, index=KOLOM_NUMERIK.index("alcohol"))
        c1, c2 = st.columns(2)
        with c1:
            tampilkan(fig_histogram(df, kolom))
        with c2:
            tampilkan(fig_boxplot(df, kolom))
        st.info(f"`{kor_q.abs().idxmax()}` memiliki korelasi terkuat dengan quality "
                f"({kor_q[kor_q.abs().idxmax()]:+.3f}). Wine merah dan putih berbeda cukup jauh "
                "(mis. total sulfur dioxide dan residual sugar), sehingga kolom `jenis` dipertahankan sebagai fitur.")


# ----------------------------------------------------------------------------
# HALAMAN: Preprocessing
# ----------------------------------------------------------------------------
def halaman_preprocessing():
    header("Preprocessing", "Data dibersihkan agar model tidak menghitung dobel dan tidak menghafal")
    gabungan, bersih, df, n_red, n_white = muat_data()
    a = audit_data()
    X_train, X_test, y_train, y_test = split_data()

    t1, t2, t3, t4 = st.tabs(["Langkah cleaning", "Sebelum vs sesudah", "Scaling", "Split & pipeline"])

    with t1:
        tabel = pd.DataFrame([
            ("Gabung red + white", f"{fmt(n_red)} + {fmt(n_white)} = {fmt(n_red + n_white)} baris",
             "pd.concat + kolom `jenis`", "Satu model untuk kedua jenis wine"),
            ("Cek duplikat", f"{fmt(a['n_duplikat'])} baris duplikat", "drop_duplicates",
             "Cegah sampel terhitung dobel dan bocor antara data latih dan uji"),
            ("Cek data kosong", f"{fmt(a['missing'])} missing", "Imputasi median/modus di dalam pipeline",
             "Aman jika ada data kosong pada data baru"),
            ("Cek anomali fisik", f"{fmt(a['negatif'])} baris bernilai negatif", "Tidak ada yang dibuang",
             "Ukuran kimia harus non-negatif"),
            ("Buat target", "quality 3–9", "is_good = 1 jika quality ≥ 7; kolom quality dibuang",
             "Ubah ke klasifikasi biner; cegah kebocoran target"),
            ("Outlier", f"{fmt(a['n_outlier_baris'])} baris (IQR)", "Dipertahankan",
             "Valid secara kimia; ditangani RobustScaler"),
            ("Skala fitur", f"Disparitas std {fmt(a['disparitas'])}x",
             "RobustScaler / StandardScaler di dalam pipeline", "K-NN dan Logistic Regression sensitif skala"),
        ], columns=["Langkah", "Kondisi data", "Tindakan", "Alasan"])
        st.dataframe(tabel, hide_index=True)
        st.caption("Semua transformasi dipelajari hanya dari data latih di dalam `Pipeline`, "
                   "lalu diterapkan ke data uji, sehingga tidak terjadi data leakage.")

    with t2:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Baris sebelum", fmt(a["n_gabungan"]))
        c2.metric("Baris sesudah", fmt(a["n_bersih"]), f"-{fmt(a['n_duplikat'])} duplikat",
                  delta_color="off")
        c3.metric("Wine bagus", fmt(a["n_bagus"]))
        c4.metric("Tidak bagus", fmt(a["n_tidak"]))
        st.subheader("Efek scaling pada satu fitur (data latih)")
        kolom = st.selectbox("Pilih fitur", KOLOM_NUMERIK, index=KOLOM_NUMERIK.index("total sulfur dioxide"))
        prep = latih_pipeline()["Logistic Regression"].named_steps["prep"]
        nama = [n.split("__")[1] for n in prep.get_feature_names_out()]
        sesudah = prep.transform(X_train)[:, nama.index(kolom)]
        tampilkan(fig_before_after(X_train[kolom].values, sesudah, kolom))
        skaler = "RobustScaler (median & IQR)" if kolom in KOLOM_ROBUST else "StandardScaler (mean & std)"
        st.caption(f"`{kolom}` diskalakan dengan {skaler}. Rata-rata sebelum = "
                   f"{X_train[kolom].mean():.3f}, std = {X_train[kolom].std():.3f}.")

    with t3:
        st.markdown("Fitur dibagi dua kelompok sesuai bentuk sebarannya:")
        skew = a["skew"]
        tabel = pd.DataFrame({
            "Fitur": KOLOM_NUMERIK,
            "Skewness": [round(skew[k], 3) for k in KOLOM_NUMERIK],
            "Skaler": ["RobustScaler" if k in KOLOM_ROBUST else "StandardScaler" for k in KOLOM_NUMERIK],
        })
        st.dataframe(tabel, hide_index=True)
        st.subheader("Uji pengaruh skala pada AUC data uji")
        ts = uji_skala()
        st.dataframe(ts)
        terbesar = ts["Selisih"].abs().idxmax()
        st.info(f"Selisih AUC terbesar terjadi pada **{terbesar}** ({ts.loc[terbesar, 'Selisih']:+.4f}). "
                "Model berbasis jarak (K-NN) sangat sensitif terhadap skala, sedangkan "
                "Decision Tree hanya memakai urutan nilai sehingga hampir tidak terpengaruh.")
        st.caption(f"Logistic Regression hanya berubah {ts.loc['Logistic Regression', 'Selisih']:+.4f}: "
                   "dengan max_iter besar solver tetap konvergen dan fiturnya hanya belasan, sehingga "
                   "sensitivitasnya terhadap skala lebih tampak pada kecepatan konvergensi dan "
                   "regularisasi daripada pada AUC akhir.")

    with t4:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Data latih", fmt(len(X_train)))
        c2.metric("Data uji", fmt(len(X_test)))
        c3.metric("Bagus (latih)", f"{y_train.mean() * 100:.1f}%".replace(".", ","))
        c4.metric("Bagus (uji)", f"{y_test.mean() * 100:.1f}%".replace(".", ","))
        st.markdown("Pemisahan dilakukan **di awal**: `test_size=0.2`, `random_state=42`, `stratify=y`.")
        st.dataframe(pd.DataFrame([
            {"Kelompok": "Numerik robust", "Langkah": "SimpleImputer(median) → RobustScaler",
             "Kolom": ", ".join(KOLOM_ROBUST)},
            {"Kelompok": "Numerik standar", "Langkah": "SimpleImputer(median) → StandardScaler",
             "Kolom": ", ".join(KOLOM_STANDAR)},
            {"Kelompok": "Kategori", "Langkah": "SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown='ignore')",
             "Kolom": ", ".join(KOLOM_KATEGORI)},
        ]), hide_index=True)
        st.code("Pipeline([('prep', ColumnTransformer(...)), ('model', Classifier(...))])",
                language="python")


# ----------------------------------------------------------------------------
# HALAMAN: PCA
# ----------------------------------------------------------------------------

def halaman_pca():
    header("Reduksi Dimensi (PCA)", "Meringkas fitur menjadi komponen utama yang menjaga sebagian besar varians")
    with st.expander("Mengapa reduksi dimensi? (ringkasan materi)"):
        st.markdown(
            "- **Tujuan:** membuang gangguan (denoising), menghemat waktu dan memori, dan memudahkan visualisasi.\n"
            "- **Curse of dimensionality:** pada dimensi sangat tinggi jarak antar titik kehilangan makna, "
            "sampel menjadi jarang (sparse), dan model mudah *overfitting*.\n"
            "- **Dua paradigma:** *feature selection* (memilih kolom asli: filter, wrapper, embedded) dan "
            "*feature extraction* (membuat kolom baru dari rangkuman kolom lama, contohnya PCA).\n"
            "- **Pada proyek ini:** seleksi fitur dilakukan di halaman Teknik Optimasi (SelectKBest), "
            "ekstraksi fitur lewat PCA di halaman ini.")
    c1, c2, c3 = st.columns(3)
    with c1:
        kartu("Scaling wajib", "PCA sensitif terhadap skala, sehingga PCA diterapkan "
              "<b>setelah</b> preprocessing (Robust/Standard scaler).")
    with c2:
        kartu("Target varians", "Jumlah komponen dipilih dari target varians "
              "(<code>n_components</code> berupa pecahan), bukan menebak jumlah kolom.")
    with c3:
        kartu("Tanpa leakage", "Scaler, PCA, dan model berada dalam satu Pipeline dan "
              "hanya dilatih dari data latih.")
    st.write("")
    target = st.slider("Target varians yang dipertahankan", 0.70, 0.99, 0.95, 0.01)
    res = analisis_pca(target)

    c1, c2, c3 = st.columns(3)
    c1.metric("Fitur asli (setelah one-hot)", res["n_asli"])
    c2.metric("Komponen utama", res["n_komp"],
              f"-{(1 - res['n_komp'] / res['n_asli']) * 100:.0f}% dimensi".replace(".", ","),
              delta_color="off")
    c3.metric("Varians terjaga", f"{fmt(res['var_terjaga'] * 100, 2)}%")

    k1, k2 = st.columns(2)
    with k1:
        tampilkan(fig_scree(res, target))
    with k2:
        tampilkan(fig_proyeksi(res))
    r = res["rasio"]
    st.caption(f"Dua komponen pertama menjelaskan {(r[0] + r[1]) * 100:.1f}% varians. Penurunan varians "
               "antar komponen cukup landai tanpa patahan (elbow) tegas: informasi tersebar di banyak "
               "arah. Titik wine bagus dan tidak bagus masih banyak bertumpuk pada PC1–PC2.")

    st.subheader("Kontribusi fitur pada tiga komponen pertama (loadings)")
    st.dataframe(res["loadings"])
    st.caption("Fitur dengan |loading| besar adalah penyumbang utama komponen tersebut. "
               "Bobot `jenis_red` dan `jenis_white` sama besar dengan tanda berlawanan, "
               "tanda bahwa komponen itu ikut membedakan wine merah dari putih.")

    st.subheader("Pengaruh PCA pada tiga model utama")
    tabel = perbandingan_pca(target)
    st.dataframe(tabel)
    naik = int((tabel["Selisih AUC"] > 0).sum())
    turun_maks = tabel["Selisih AUC"].idxmin()
    st.info(f"Dengan PCA (varians {int(round(target * 100))}%), AUC naik pada {naik} dari 3 model; "
            f"penurunan terbesar pada {turun_maks} ({tabel.loc[turun_maks, 'Selisih AUC']:+.4f}). "
            f"Data hanya memiliki {res['n_asli']} fitur dengan korelasi sedang, sehingga PCA "
            "terutama menyederhanakan dimensi dan tidak otomatis menaikkan akurasi; ada "
            "informasi yang ikut terbuang saat komponen dibuang.")

    st.header("Pipeline end-to-end dan tuning")
    st.markdown("Seluruh tahap disatukan: `preprocessor → PCA → HistGradientBoostingClassifier` "
                "(`class_weight='balanced'`), disetel dengan `RandomizedSearchCV` (4 kombinasi acak, "
                "validasi silang 3 lipatan stratified, metrik `roc_auc`). Karena PCA dan preprocessor "
                "berada di dalam pipeline, setiap lipatan mempelajari ulang parameternya dari data "
                "latih lipatan itu saja, sehingga tuning bebas kebocoran.")
    hp = pipeline_pca_hgb()
    bp = hp["params"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Komponen PCA terpilih", hp["n_komp"])
    c2.metric("ROC-AUC rata-rata CV", f"{hp['cv']:.4f}")
    c3.metric("ROC-AUC data uji (dengan PCA)", f"{hp['banding'].loc['Dengan PCA', 'ROC-AUC']:.4f}")
    st.caption("Parameter terbaik: " + ", ".join(f"`{k}` = {v}" for k, v in bp.items()))
    st.subheader("Classification report data uji (dengan PCA)")
    st.dataframe(hp["laporan"])

    st.subheader("Pembanding tanpa PCA")
    st.dataframe(hp["banding"])
    d = hp["banding"]
    if d.loc["Tanpa PCA", "ROC-AUC"] > d.loc["Dengan PCA", "ROC-AUC"]:
        st.info(f"Tanpa PCA, ROC-AUC data uji {d.loc['Tanpa PCA', 'ROC-AUC']:.4f} berbanding "
                f"{d.loc['Dengan PCA', 'ROC-AUC']:.4f} dengan PCA. Pada dataset ini PCA justru "
                "menurunkan kinerja: kolom hanya belasan sehingga hampir tidak ada yang perlu "
                "dikompresi, dan model berbasis pohon tahan multikolinearitas serta mampu memanfaatkan "
                "sinyal pada komponen bervarians kecil yang terbuang oleh PCA. PCA bukan langkah wajib; "
                "nilainya paling besar pada data berdimensi tinggi dengan fitur sangat berkorelasi, "
                "dan tetap berguna untuk visualisasi.")
    else:
        st.info(f"ROC-AUC dengan PCA {d.loc['Dengan PCA', 'ROC-AUC']:.4f} dan tanpa PCA "
                f"{d.loc['Tanpa PCA', 'ROC-AUC']:.4f}. PCA tidak merugikan pada pipeline ini, tetapi "
                "manfaatnya kecil karena fitur hanya belasan.")
    st.caption("RandomizedSearchCV bersifat acak terkontrol (`random_state=42`); angka dapat bergeser "
               "tipis antar versi scikit-learn.")

    st.subheader("Uji kriteria keberhasilan pipeline (assertion)")
    st.dataframe(hp["asersi"], hide_index=True)
    st.caption("Kelima uji memastikan pipeline aman dipakai pada data baru, termasuk kategori jenis "
               "wine yang belum pernah dilihat saat pelatihan (diubah menjadi vektor nol oleh "
               "`OneHotEncoder(handle_unknown='ignore')`).")


# ----------------------------------------------------------------------------
# HALAMAN: Teknik Optimasi
# ----------------------------------------------------------------------------
def halaman_optimasi():
    header("Teknik Optimasi", "Seleksi fitur (SelectKBest) dan Hyperparameter Optimization (Grid Search)")
    t1, t2, t3 = st.tabs(["Latar belakang", "Skema & Grid Search", "Hasil sebelum vs sesudah"])
    a = audit_data()

    with t1:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Mengapa perlu optimasi?")
            st.markdown(
                f"- Pengaturan bawaan model belum tentu optimal (mis. nilai `C`, `K`, atau `max_depth`).\n"
                f"- {a['n_vif']} dari {len(KOLOM_NUMERIK)} fitur memiliki VIF > 10 "
                f"({', '.join(a['vif'][a['vif'] > 10].index) or '-'}), dan ada "
                f"{len(a['pasangan'])} pasangan fitur berkorelasi kuat, sehingga sebagian "
                "fitur redundan dan menambah noise.\n"
                "- Pohon yang terlalu dalam *overfitting* (lihat eksperimen `max_depth`).\n"
                "- Dengan kelas bagus yang minoritas, pemilihan parameter dilakukan dengan "
                "metrik **ROC-AUC** agar tidak terkecoh oleh accuracy.")
        with c2:
            st.subheader("Teknik yang dipilih")
            kartu("1. Feature Selection", "<code>SelectKBest (f_classif)</code> memilih k fitur "
                  "yang paling relevan terhadap kelas bagus.")
            st.write("")
            kartu("2. Hyperparameter Optimization", "<b>Grid Search 5-fold</b> mencari kombinasi "
                  "terbaik k dan hyperparameter tiap model.")

    with t2:
        st.markdown("Pipeline: `ColumnTransformer → SelectKBest → Model`, dengan `StratifiedKFold` "
                    "(5 lipatan) dan `scoring='roc_auc'`. Pencarian hanya memakai **data latih**.")
        st.dataframe(pd.DataFrame([
            {"Model": "Logistic Regression", "Grid": "k ∈ {5, 8, 11, 13}; C ∈ {0,01; 0,1; 1; 10}"},
            {"Model": "K-NN", "Grid": "k ∈ {5, 8, 11, 13}; n_neighbors ∈ {5, 11, 21, 31}; weights ∈ {uniform, distance}"},
            {"Model": "Decision Tree", "Grid": "k ∈ {5, 8, 11, 13}; max_depth ∈ {3, 4, 5, 6, 8}; min_samples_leaf ∈ {1, 5, 10, 20}"},
        ]), hide_index=True)

    with t3:
        hasil, tabel, param, fitur = jalankan_optimasi()
        st.dataframe(param, hide_index=True)
        st.subheader("Metrik pada data uji")
        st.dataframe(tabel)
        terbaik = tabel["Selisih AUC"].idxmax()
        st.info(f"Peningkatan AUC terbesar pada **{terbaik}** ({tabel.loc[terbaik, 'Selisih AUC']:+.4f}). "
                "Optimasi memilih parameter dari validasi silang, sehingga hasilnya pada data uji "
                "bisa naik tipis atau bahkan sedikit turun; itu wajar.")
        st.subheader("Fitur terpilih oleh SelectKBest")
        st.dataframe(fitur, hide_index=True)
        n = len(tabel)
        fig, ax = plt.subplots(figsize=(6, 3.4))
        x = np.arange(n)
        ax.bar(x - 0.2, tabel["AUC sebelum"], 0.4, label="Sebelum", color=ABU)
        ax.bar(x + 0.2, tabel["AUC sesudah"], 0.4, label="Sesudah", color=AKSEN)
        ax.set_xticks(x)
        ax.set_xticklabels(tabel.index, fontsize=8)
        ax.set_ylim(min(tabel[["AUC sebelum", "AUC sesudah"]].min()) - 0.05, 1)
        ax.set_ylabel("ROC-AUC (data uji)")
        ax.legend()
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        tampilkan(fig)


# ----------------------------------------------------------------------------
# HALAMAN: Modelling & Evaluasi
# ----------------------------------------------------------------------------
def halaman_modelling():
    header("Modelling & Evaluasi", "Tiga algoritma: Logistic Regression, K-NN, dan Decision Tree")
    a = audit_data()
    X_train, X_test, y_train, y_test = split_data()
    tabel, cm_dict, roc_dict, baseline = evaluasi()

    t0, t1, t2, t3, t4, t5, t6 = st.tabs(["Tiga paradigma", "Audit & pemilihan", "Validasi silang", "Metrik evaluasi",
                                      "Confusion matrix & ROC", "Eksperimen", "Interpretasi"])
    with t0:
        st.markdown("Tiga cara berpikir algoritma pada modul perkuliahan: berbasis **garis pemisah** "
                    "(parametrik linear), berbasis **kesamaan tetangga** (distance-based), dan berbasis "
                    "**diagram alur bertingkat** (tree-based).")
        st.dataframe(pd.DataFrame([
            ("Bentuk keputusan", "Garis lurus / bidang datar", "Wilayah fleksibel mengikuti sebaran titik",
             "Kotak-kotak bertingkat (if-then)"),
            ("Transparansi", "Tinggi: terlihat dari besaran bobot", "Rendah: bersandar pada kemiripan tetangga",
             "Sangat tinggi: bagan alur terbaca runtut"),
            ("Pengaruh skala fitur", "Sensitif: skala timpang menyulitkan kestabilan",
             "Sangat sensitif: variabel bernilai besar menelan variabel kecil", "Kebal: hanya melihat urutan nilai"),
            ("Ketahanan outlier", "Rentan: titik ekstrem menarik garis pemisah", "Rentan, terutama K kecil",
             "Tahan: nilai ekstrem tetap masuk sisi partisi yang sama"),
            ("Beban komputasi saat prediksi", "Instan", "Berat: memindai seluruh basis data", "Cepat"),
            ("Kelemahan utama", "Kaku pada pola melengkung", "Lambat dan buta skala", "Mudah overfitting"),
        ], columns=["Aspek", "Logistic Regression", "K-NN", "Decision Tree"]), hide_index=True)
        st.caption("Klaim pada tabel diuji langsung pada data wine di tab Eksperimen dan halaman "
                   "Preprocessing (pengaruh skala, overfitting pohon, pemilihan K).")

    with t1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rasio N/d (latih / fitur)", f"{fmt(len(X_train) / X_train.shape[1], 1)} : 1")
        c2.metric("Fitur dengan VIF > 10", f"{a['n_vif']} dari {len(KOLOM_NUMERIK)}")
        c3.metric("Pasangan korelasi |r| > 0,7", len(a["pasangan"]))
        c4.metric("Disparitas skala (std)", f"{fmt(a['disparitas'])}x")
        st.subheader("Pemetaan temuan audit ke algoritma")
        st.dataframe(pd.DataFrame([
            ("Fitur berkorelasi dan skala berbeda", "Logistic Regression",
             "Model linear yang transparan; bobot terbaca setelah scaling; class_weight untuk kelas minoritas"),
            ("Skala berbeda jauh, pola lokal", "K-NN",
             "Efektif setelah scaling; menangkap pola lokal tanpa asumsi linear"),
            ("Outlier, skewness, dan VIF tinggi", "Decision Tree",
             "Invarian terhadap skala dan tahan outlier; aturan percabangan mudah dibaca"),
        ], columns=["Temuan audit", "Algoritma", "Alasan"]), hide_index=True)
        st.subheader("Konfigurasi 3 model")
        st.dataframe(pd.DataFrame([
            {"Model": "Logistic Regression", "Konfigurasi": "class_weight='balanced', max_iter=1000, random_state=42"},
            {"Model": "K-NN (K=5)", "Konfigurasi": "n_neighbors=5"},
            {"Model": "Decision Tree (depth=5)", "Konfigurasi": "max_depth=5, class_weight='balanced', random_state=42"},
        ]), hide_index=True)

    with t2:
        st.markdown("`StratifiedKFold` (5 lipatan, shuffle, `random_state=42`) dengan metrik `roc_auc` "
                    "pada **data latih**.")
        cv = validasi_silang()
        st.dataframe(cv)
        selisih = (cv["AUC data uji"] - cv["AUC rata-rata CV"]).abs().max()
        st.caption(f"Selisih terbesar antara AUC CV dan AUC data uji: {selisih:.4f}. Selisih dan "
                   "simpangan baku yang kecil menandakan model stabil.")

    with t3:
        st.dataframe(tabel)
        c1, c2, c3 = st.columns(3)
        c1.metric("Baseline akurasi (tebak mayoritas)", f"{baseline:.4f}")
        c2.metric("ROC-AUC tertinggi", f"{tabel['ROC-AUC'].max():.4f}", tabel["ROC-AUC"].idxmax(), delta_color="off")
        c3.metric("Recall tertinggi", f"{tabel['Recall'].max():.4f}", tabel["Recall"].idxmax(), delta_color="off")
        st.caption("Baseline = `1 - y_test.mean()`. Model yang berguna harus unggul pada Recall/F1/AUC, "
                   "bukan sekadar accuracy.")

    with t4:
        tampilkan(fig_confusion(cm_dict))
        baris = []
        for nama, cm in cm_dict.items():
            tn, fp, fn, tp = cm.ravel()
            baris.append({"Model": nama, "TN": tn, "FP": fp, "FN": fn, "TP": tp})
        st.dataframe(pd.DataFrame(baris).set_index("Model"))
        st.caption("TN: tidak bagus diprediksi tidak bagus · FP: tidak bagus diprediksi bagus · "
                   "FN: bagus diprediksi tidak bagus · TP: bagus diprediksi bagus.")
        c1, _ = st.columns(2)
        with c1:
            tampilkan(fig_roc(roc_dict, y_test))

    with t5:
        st.subheader("Overfitting Decision Tree menurut max_depth")
        td = eksperimen_depth()
        c1, c2 = st.columns(2)
        with c1:
            st.dataframe(td, hide_index=True)
        with c2:
            tampilkan(fig_garis_ganda(td, "max_depth", ["AUC_latih", "AUC_uji", "F1_uji"],
                                      "Decision Tree: skor menurut max_depth", "max_depth"))
        st.info("Semakin dalam pohon, **AUC latih** naik mendekati 1 sementara **AUC uji** turun: "
                "tanda *overfitting* (pohon menghafal data latih).")
        st.subheader("Pemilihan K pada K-NN")
        tk = eksperimen_k()
        c1, c2 = st.columns(2)
        with c1:
            st.dataframe(tk, hide_index=True)
        with c2:
            tampilkan(fig_garis_ganda(tk, "K", ["AUC_uji", "Recall_uji"], "K-NN: skor menurut K", "K"))
        st.info("K kecil peka terhadap derau; K besar menghaluskan batas keputusan tetapi cenderung "
                "memprediksi kelas mayoritas sehingga **Recall** kelas bagus turun.")
        st.caption("K pada tabel dibandingkan memakai data uji hanya untuk ilustrasi; pada pemodelan "
                   "sebenarnya K dipilih lewat validasi silang pada data latih agar data uji tetap murni.")
        st.subheader("Pengaruh skala fitur")
        st.dataframe(uji_skala())

    with t6:
        bobot, imp, aturan = interpretasi()
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Bobot Logistic Regression")
            st.caption("Positif (merah) menaikkan peluang wine bagus; negatif (biru) menurunkannya.")
            tampilkan(fig_batang_horizontal(bobot, "Bobot (koefisien)", signed=True))
            st.dataframe(bobot.round(3).rename("Bobot").to_frame())
        with c2:
            st.subheader("Feature importance Decision Tree (depth=5)")
            n_top = st.slider("Tampilkan fitur teratas", 3, len(imp), min(6, len(imp)))
            tampilkan(fig_batang_horizontal(imp.head(n_top), "Feature importance"))
            st.dataframe(imp.head(n_top).round(3).rename("Importance").to_frame())
        v_top = a["vif"].get(bobot.index[0])
        if v_top is not None and v_top > 10:
            st.info(f"Bobot terbesar Logistic Regression dimiliki `{bobot.index[0]}` ({bobot.iloc[0]:+.3f}), "
                    "padahal fitur yang paling berkorelasi dengan kualitas adalah alcohol. Penyebabnya "
                    f"multikolinearitas: `{bobot.index[0]}` memiliki VIF {v_top:.2f} dan sangat berkaitan "
                    "dengan gula dan alkohol, sehingga bobot ketiganya saling mengimbangi dan tidak bisa "
                    "dibaca terpisah. Selain itu RobustScaler dan StandardScaler menghasilkan skala yang "
                    "tidak identik. Untuk menjelaskan alasan keputusan, aturan Decision Tree lebih mudah dipercaya.")
        st.caption(f"Pada Decision Tree (depth=5), `{imp.index[0]}` menyumbang {imp.iloc[0] * 100:.1f}% "
                   f"total importance dan `{imp.index[1]}` {imp.iloc[1] * 100:.1f}%.")
        st.subheader("Aturan pohon kedalaman 3 (satuan asli)")
        st.caption("Pohon dilatih pada nilai asli (tanpa skala) agar ambang batas mudah dibaca.")
        st.code(aturan, language="text")


# ----------------------------------------------------------------------------
# HALAMAN: Prediksi satu wine
# ----------------------------------------------------------------------------
def _batas_fitur():
    X_train = split_data()[0]
    batas = {}
    for k in KOLOM_NUMERIK:
        lo, hi, med = float(X_train[k].min()), float(X_train[k].max()), float(X_train[k].median())
        langkah = 0.001 if hi - lo < 2 else (0.01 if hi - lo < 20 else 0.1)
        batas[k] = (lo, hi, med, langkah)
    return batas


def _isi_median():
    for k, (_, _, med, _) in _batas_fitur().items():
        st.session_state[f"in_{k}"] = med
    st.session_state["in_jenis"] = "red"
    st.session_state.pop("contoh_info", None)


def _isi_contoh(label_target):
    _, X_test, _, y_test = split_data()
    baris = X_test[y_test == label_target].sample(1)
    for k in KOLOM_NUMERIK:
        lo, hi, _, _ = _batas_fitur()[k]
        st.session_state[f"in_{k}"] = float(min(max(baris.iloc[0][k], lo), hi))
    st.session_state["in_jenis"] = str(baris.iloc[0]["jenis"])
    st.session_state["contoh_info"] = LABEL_KELAS[label_target]


def halaman_prediksi():
    header("Prediksi Satu Wine", "Masukkan 11 ukuran kimia dan jenis wine, lalu model memprediksi bagus atau tidak")
    st.subheader("1. Pilih model dan contoh data")
    modelmap = semua_model()
    if "in_jenis" not in st.session_state:
        _isi_median()

    c1, c2 = st.columns([1.3, 1])
    nama_model = c1.selectbox("Model", list(modelmap.keys()), index=0)
    ambang = c2.slider("Ambang probabilitas bagus", 0.05, 0.95, 0.50, 0.05,
                       help="Wine diprediksi 'bagus' bila probabilitas ≥ ambang. "
                            "Menurunkan ambang menaikkan recall tetapi menambah false positive.")
    b1, b2, b3, _ = st.columns([1, 1.2, 1.3, 1.5])
    b1.button("Median semua", on_click=_isi_median, width="stretch")
    b2.button("Contoh bagus", on_click=_isi_contoh, args=(1,), width="stretch")
    b3.button("Contoh tidak bagus", on_click=_isi_contoh, args=(0,), width="stretch")
    if st.session_state.get("contoh_info"):
        st.caption(f"Form diisi dengan sampel acak dari data uji yang kelas aktualnya "
                   f"**{st.session_state['contoh_info']}**.")

    st.subheader("2. Ukuran kimia wine")
    batas = _batas_fitur()
    kiri, kanan = st.columns([1.5, 1])
    with kiri:
        jenis = st.radio("Jenis wine", ["red", "white"], key="in_jenis", horizontal=True)
        nilai = {}
        cols = st.columns(2)
        for i, k in enumerate(KOLOM_NUMERIK):
            lo, hi, _, langkah = batas[k]
            with cols[i % 2]:
                nilai[k] = st.slider(k, min_value=lo, max_value=hi, step=langkah, key=f"in_{k}",
                                     help=f"{INFO_FITUR[k][1]} ({INFO_FITUR[k][0]})",
                                     format="%.3f" if langkah < 0.01 else "%.2f")
    X_train = split_data()[0]
    x_baru = pd.DataFrame([{**nilai, "jenis": jenis}])[list(X_train.columns)]

    with kanan:
        st.subheader("Hasil prediksi")
        proba = float(modelmap[nama_model].predict_proba(x_baru)[0, 1])
        if proba >= ambang:
            st.success(f"**Bagus** (is_good = 1) menurut {nama_model}")
        else:
            st.warning(f"**Tidak bagus** (is_good = 0) menurut {nama_model}")
        st.metric("Probabilitas wine bagus", f"{proba * 100:.1f}%".replace(".", ","))
        st.progress(min(max(proba, 0.0), 1.0))
        st.caption(f"Ambang yang dipakai: {ambang:.2f}")

        st.subheader("Perbandingan semua model")
        baris = []
        for nama, p in modelmap.items():
            pr = float(p.predict_proba(x_baru)[0, 1])
            baris.append({"Model": nama, "P(bagus) %": round(pr * 100, 1),
                          "Prediksi": LABEL_KELAS[int(pr >= ambang)]})
        st.dataframe(pd.DataFrame(baris).set_index("Model"))
    with st.expander("Data input yang dikirim ke model"):
        st.dataframe(x_baru, hide_index=True)
    st.caption("Aplikasi ini untuk pembelajaran; hasil prediksi bukan pengganti penilaian ahli.")


# ----------------------------------------------------------------------------
# HALAMAN: Prediksi massal (CSV)
# ----------------------------------------------------------------------------
def prediksi_dataframe(data, model, jenis_default, ambang):
    """Prediksi massal. `data` = DataFrame mentah dari CSV. Mengembalikan (hasil, y_aktual|None)."""
    data = data.copy()
    data.columns = [str(c).strip() for c in data.columns]
    kurang = [k for k in KOLOM_NUMERIK if k not in data.columns]
    if kurang:
        raise ValueError("Kolom wajib tidak ditemukan: " + ", ".join(kurang))
    X = data[KOLOM_NUMERIK].apply(pd.to_numeric, errors="coerce")
    if "jenis" in data.columns:
        X["jenis"] = data["jenis"].astype(str).str.strip().str.lower()
    else:
        X["jenis"] = jenis_default
    X = X[list(split_data()[0].columns)]
    proba = model.predict_proba(X)[:, 1]
    hasil = data.copy()
    hasil["P(bagus)"] = proba.round(4)
    hasil["prediksi"] = np.where(proba >= ambang, "Bagus", "Tidak bagus")
    y = None
    if "is_good" in data.columns:
        y = pd.to_numeric(data["is_good"], errors="coerce")
    elif "quality" in data.columns:
        y = (pd.to_numeric(data["quality"], errors="coerce") >= 7).astype(float)
        y[pd.to_numeric(data["quality"], errors="coerce").isna()] = np.nan
    return hasil, y


def halaman_massal():
    header("Prediksi Massal (CSV)", "Unggah berkas CSV berisi banyak wine, model memprediksi semuanya sekaligus")
    with st.expander("Format berkas yang diterima", expanded=True):
        st.markdown(
            "- Wajib memuat **11 kolom fitur** dengan nama seperti pada dataset "
            "(mis. `fixed acidity`, `alcohol`).\n"
            "- Kolom `jenis` (red/white) **opsional**; jika tidak ada, dipakai pilihan di bawah.\n"
            "- Kolom `quality` atau `is_good` **opsional**; jika ada, metrik evaluasi ikut dihitung.\n"
            "- Pemisah koma atau titik koma, desimal memakai titik.")
        bersih = muat_data()[1]
        contoh = bersih.sample(10, random_state=1)
        st.download_button("Unduh contoh CSV (10 baris)", contoh.to_csv(index=False).encode("utf-8"),
                           "contoh_wine.csv", "text/csv")

    modelmap = semua_model()
    c1, c2, c3 = st.columns([1.3, 1, 1])
    nama_model = c1.selectbox("Model", list(modelmap.keys()))
    ambang = c2.slider("Ambang probabilitas bagus", 0.05, 0.95, 0.50, 0.05)
    jenis_default = c3.radio("Jenis jika kolom `jenis` tidak ada", ["red", "white"], horizontal=True)

    up = st.file_uploader("Unggah CSV", type=["csv"])
    if up is None:
        st.info("Unggah berkas CSV untuk memulai, atau unduh contoh format di atas.")
        return
    try:
        data = pd.read_csv(up, sep=None, engine="python")
        hasil, y = prediksi_dataframe(data, modelmap[nama_model], jenis_default, ambang)
    except Exception as e:  # tampilkan pesan ramah, bukan traceback
        st.error(f"Gagal memproses berkas: {e}")
        return

    n_bagus = int((hasil["prediksi"] == "Bagus").sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah wine", fmt(len(hasil)))
    c2.metric("Diprediksi bagus", fmt(n_bagus))
    c3.metric("Diprediksi tidak bagus", fmt(len(hasil) - n_bagus))
    st.dataframe(hasil)
    st.download_button("Unduh hasil prediksi (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                       "hasil_prediksi_wine.csv", "text/csv")

    if y is not None and y.notna().sum() > 0:
        ok = y.notna()
        yt = y[ok].astype(int).values
        yp = (hasil.loc[ok, "P(bagus)"].values >= ambang).astype(int)
        st.subheader("Evaluasi terhadap label di berkas")
        m = {"Accuracy": accuracy_score(yt, yp), "Precision": precision_score(yt, yp, zero_division=0),
             "Recall": recall_score(yt, yp, zero_division=0), "F1": f1_score(yt, yp, zero_division=0)}
        if len(set(yt)) == 2:
            m["ROC-AUC"] = roc_auc_score(yt, hasil.loc[ok, "P(bagus)"].values)
        st.dataframe(pd.DataFrame([m]).round(4), hide_index=True)
        cm = confusion_matrix(yt, yp, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        ConfusionMatrixDisplay(cm, display_labels=LABEL_KELAS).plot(ax=ax, colorbar=False, cmap="Blues")
        fig.tight_layout()
        tampilkan(fig)
        st.caption("Catatan: bila berkas berisi wine yang juga dipakai melatih model, "
                   "metrik akan terlihat lebih baik dari kenyataan.")


# ----------------------------------------------------------------------------
# HALAMAN: Kesimpulan & Saran
# ----------------------------------------------------------------------------
def halaman_kesimpulan():
    header("Kesimpulan & Saran", "Ringkasan temuan; semua angka dihitung dari hasil model di atas")
    a = audit_data()
    tabel, _, _, baseline = evaluasi()
    cv = validasi_silang()
    skala = uji_skala()
    depth = eksperimen_depth()
    kdf = eksperimen_k()
    _, opt, _, _ = jalankan_optimasi()

    m_auc = tabel["ROC-AUC"].idxmax()
    m_rec = tabel["Recall"].idxmax()
    m_f1 = tabel["F1"].idxmax()
    knn_skala = skala.loc["K-NN (K=5)", "Selisih"]
    d_terbaik = depth.loc[depth["AUC_uji"].idxmax()]
    d_maks = depth.iloc[-1]
    k_terbaik = kdf.loc[kdf["AUC_uji"].idxmax()]
    o_terbaik = opt["Selisih AUC"].idxmax()
    ubah = ", ".join(f"{n} {r['Selisih AUC']:+.4f}" for n, r in opt.iterrows())
    catatan_rec = ""
    if opt.loc[o_terbaik, "Recall sesudah"] < opt.loc[o_terbaik, "Recall sebelum"]:
        catatan_rec = (f" Namun recall turun dari {opt.loc[o_terbaik, 'Recall sebelum']:.4f} "
                       f"menjadi {opt.loc[o_terbaik, 'Recall sesudah']:.4f}.")

    st.header("Kesimpulan")
    c1, c2 = st.columns(2)
    with c1:
        kartu("Model terbaik",
              f"ROC-AUC tertinggi: <b>{m_auc}</b> ({tabel.loc[m_auc, 'ROC-AUC']:.4f}). "
              f"Recall kelas bagus tertinggi: <b>{m_rec}</b> ({tabel.loc[m_rec, 'Recall']:.4f}). "
              f"F1 tertinggi: <b>{m_f1}</b> ({tabel.loc[m_f1, 'F1']:.4f}).")
        st.write("")
        kartu("Accuracy menyesatkan",
              f"Menebak \"tidak bagus\" untuk semua wine sudah akurat <b>{baseline:.4f}</b>. "
              "K-NN memiliki accuracy tinggi tetapi menemukan lebih sedikit wine bagus "
              f"(recall {tabel.loc['K-NN (K=5)', 'Recall']:.4f}) dibanding model ber-<i>class_weight</i>.")
        st.write("")
        kartu("Skala fitur",
              f"Tanpa scaling, AUC K-NN berubah <b>{knn_skala:+.4f}</b>; "
              "model berbasis jarak wajib diskalakan, Decision Tree tidak.")
    with c2:
        kartu("Overfitting",
              f"AUC uji Decision Tree tertinggi pada max_depth = <b>{d_terbaik['max_depth']}</b> "
              f"({d_terbaik['AUC_uji']:.4f}); tanpa batas kedalaman AUC latih "
              f"{d_maks['AUC_latih']:.4f} tetapi AUC uji hanya {d_maks['AUC_uji']:.4f}.")
        st.write("")
        kartu("Nilai K",
              f"AUC uji K-NN terbaik pada K = <b>{int(k_terbaik['K'])}</b> "
              f"({k_terbaik['AUC_uji']:.4f}); K besar menurunkan recall.")
        st.write("")
        kartu("Optimasi",
              f"Grid Search + SelectKBest paling membantu pada <b>{o_terbaik}</b> "
              f"(AUC {opt.loc[o_terbaik, 'Selisih AUC']:+.4f}).{catatan_rec} "
              f"Perubahan AUC semua model: {ubah}. Parameter dipilih dari validasi silang, "
              "sehingga tidak menjamin naik pada data uji.")
    st.write("")
    st.header("Memilih algoritma sesuai tujuan")
    lr, kn, dt = "Logistic Regression", "K-NN (K=5)", "Decision Tree (depth=5)"
    c1, c2, c3 = st.columns(3)
    with c1:
        kartu("Stabil dan seimbang",
              f"<b>Logistic Regression</b>: AUC CV {cv.loc[lr, 'AUC rata-rata CV']:.4f} "
              f"(simpangan baku {cv.loc[lr, 'Simpangan baku']:.4f}), F1 {tabel.loc[lr, 'F1']:.4f}, "
              f"recall {tabel.loc[lr, 'Recall']:.4f}. Cocok bila ingin menemukan banyak wine bagus "
              "dengan hasil yang stabil.")
    with c2:
        kartu("Hemat salah tuduh",
              f"<b>K-NN</b>: accuracy {tabel.loc[kn, 'Accuracy']:.4f} dan precision "
              f"{tabel.loc[kn, 'Precision']:.4f}, tetapi recall {tabel.loc[kn, 'Recall']:.4f}. "
              "Wajib memakai fitur terskala dan K dipilih lewat validasi silang.")
    with c3:
        kartu("Mudah dijelaskan",
              f"<b>Decision Tree</b>: recall {tabel.loc[dt, 'Recall']:.4f} dengan aturan yang bisa "
              f"dibaca, tetapi precision {tabel.loc[dt, 'Precision']:.4f} dan overfitting bila "
              "kedalamannya tidak dibatasi.")
    hp = pipeline_pca_hgb()["banding"]
    st.write("")
    if hp.loc["Tanpa PCA", "ROC-AUC"] > hp.loc["Dengan PCA", "ROC-AUC"]:
        kartu("Keputusan soal PCA",
              f"Pada pipeline HistGradientBoosting, ROC-AUC tanpa PCA {hp.loc['Tanpa PCA', 'ROC-AUC']:.4f} "
              f"lebih tinggi daripada dengan PCA {hp.loc['Dengan PCA', 'ROC-AUC']:.4f}. Karena itu "
              "model utama dibangun <b>tanpa PCA</b>; PCA tetap berguna untuk visualisasi dan data "
              "berdimensi tinggi.")
    else:
        kartu("Keputusan soal PCA",
              f"ROC-AUC dengan PCA {hp.loc['Dengan PCA', 'ROC-AUC']:.4f} dan tanpa PCA "
              f"{hp.loc['Tanpa PCA', 'ROC-AUC']:.4f}; manfaat PCA kecil karena fitur hanya belasan.")
    st.write("")
    st.markdown(f"Validasi silang menunjukkan model stabil: AUC CV berkisar "
                f"{cv['AUC rata-rata CV'].min():.4f}–{cv['AUC rata-rata CV'].max():.4f}, "
                f"dengan simpangan baku maksimum {cv['Simpangan baku'].max():.4f}.")

    st.header("Saran")
    st.markdown(
        "1. **Atur ambang probabilitas.** Bila tujuan utama menemukan wine bagus (recall tinggi), "
        "turunkan ambang pada halaman prediksi atau pilih ambang dari kurva precision-recall.\n"
        f"2. **Tangani ketimpangan kelas** (rasio {fmt(a['rasio'], 2)} : 1) dengan SMOTE atau "
        "penyesuaian bobot kelas yang lebih halus.\n"
        "3. **Coba model ensemble** seperti Random Forest atau Gradient Boosting yang biasanya "
        "lebih kuat pada data tabular.\n"
        "4. **Rekayasa fitur**, mis. rasio free/total sulfur dioxide atau interaksi alkohol dan density.\n"
        "5. **Skor kualitas berasal dari selera penguji**, sehingga ada batas atas akurasi yang "
        "wajar dicapai hanya dari ukuran kimia.")
    st.caption("Proyek ini untuk pembelajaran dan bukan pengganti penilaian ahli (sommelier).")


# ----------------------------------------------------------------------------
# Navigasi bergrup
# ----------------------------------------------------------------------------
halaman = st.navigation({
    "Pengantar": [
        st.Page(halaman_beranda, title="Beranda", icon=":material/home:", url_path="beranda", default=True),
        st.Page(halaman_dataset, title="Tentang Dataset", icon=":material/database:", url_path="dataset"),
        st.Page(halaman_eda, title="Eksplorasi Data (EDA)", icon=":material/bar_chart:", url_path="eda"),
    ],
    "Pengolahan & Model": [
        st.Page(halaman_preprocessing, title="Preprocessing", icon=":material/tune:", url_path="preprocessing"),
        st.Page(halaman_pca, title="Reduksi Dimensi (PCA)", icon=":material/scatter_plot:", url_path="pca"),
        st.Page(halaman_optimasi, title="Teknik Optimasi", icon=":material/auto_fix_high:", url_path="optimasi"),
        st.Page(halaman_modelling, title="Modelling & Evaluasi", icon=":material/model_training:", url_path="modelling"),
    ],
    "Penerapan": [
        st.Page(halaman_prediksi, title="Prediksi Satu Wine", icon=":material/wine_bar:", url_path="prediksi"),
        st.Page(halaman_massal, title="Prediksi Massal (CSV)", icon=":material/upload_file:", url_path="massal"),
        st.Page(halaman_kesimpulan, title="Kesimpulan & Saran", icon=":material/task_alt:", url_path="kesimpulan"),
    ],
})

with st.sidebar:
    st.divider()
    st.caption("Tugas UAS Machine Learning\n\nKlasifikasi Kualitas Wine - Dataset Wine Quality")
    st.markdown("**Disusun oleh**")
    for _nama, _nim in PENYUSUN:
        st.markdown(f"{_nama}  \n({_nim})")

halaman.run()
