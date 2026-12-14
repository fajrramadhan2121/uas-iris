import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

st.set_page_config(page_title="Klasifikasi Bunga Iris", page_icon="🌸", layout="centered")

RANDOM_STATE = 42
KELAS_MINOR = 1      # versicolor
JUMLAH_MINOR = 10


@st.cache_resource
def latih_model():
    """Melatih model terbaik dari Notebook 2: SVM + Class Weighting pada data Iris imbalance."""
    iris = load_iris()
    X, y = iris.data, iris.target

    # Simulasi data imbalance (sama dengan notebook): versicolor dikurangi menjadi 10 data
    rng = np.random.RandomState(RANDOM_STATE)
    idx_minor = rng.choice(np.where(y == KELAS_MINOR)[0], JUMLAH_MINOR, replace=False)
    idx_imb = np.sort(np.concatenate([np.where(y != KELAS_MINOR)[0], idx_minor]))
    X_imb, y_imb = X[idx_imb], y[idx_imb]

    # SVM + Class Weighting
    model = SVC(random_state=RANDOM_STATE, probability=True)
    model.fit(X_imb, y_imb, sample_weight=compute_sample_weight("balanced", y_imb))

    data = pd.DataFrame(X_imb, columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])
    data["species"] = [iris.target_names[k] for k in y_imb]
    return model, list(iris.target_names), data


model, nama_kelas, data_latih = latih_model()

# ---------------- Tampilan ----------------
st.title("🌸 Klasifikasi Bunga Iris")
st.write(
    "Aplikasi ini memprediksi jenis bunga Iris (**setosa**, **versicolor**, atau **virginica**) "
    "berdasarkan ukuran kelopak dan mahkota bunga."
)
st.caption("Model: SVM + Class Weighting, dilatih pada data Iris yang dibuat tidak seimbang (setosa 50, versicolor 10, virginica 50).")

st.subheader("Masukkan ukuran bunga (cm)")
kol1, kol2 = st.columns(2)
with kol1:
    sepal_length = st.slider("Sepal length (panjang kelopak)", 4.0, 8.0, 5.8, 0.1)
    sepal_width = st.slider("Sepal width (lebar kelopak)", 2.0, 4.5, 3.0, 0.1)
with kol2:
    petal_length = st.slider("Petal length (panjang mahkota)", 1.0, 7.0, 4.3, 0.1)
    petal_width = st.slider("Petal width (lebar mahkota)", 0.1, 2.5, 1.3, 0.1)

if st.button("Prediksi", type="primary", use_container_width=True):
    data_baru = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediksi = nama_kelas[model.predict(data_baru)[0]]
    peluang = model.predict_proba(data_baru)[0]

    st.success(f"Hasil prediksi: **{prediksi.upper()}**")

    st.write("Tingkat keyakinan model untuk setiap jenis:")
    tabel_peluang = pd.DataFrame({"Jenis": nama_kelas, "Peluang (%)": (peluang * 100).round(1)}).set_index("Jenis")
    st.bar_chart(tabel_peluang)

    st.write("Posisi data yang kamu masukkan dibanding data latih (petal length vs petal width):")
    titik = data_latih[["petal_length", "petal_width", "species"]].copy()
    titik["ukuran"] = 40
    titik = pd.concat([titik, pd.DataFrame([{"petal_length": petal_length, "petal_width": petal_width,
                                             "species": "DATA KAMU", "ukuran": 400}])])
    st.scatter_chart(titik, x="petal_length", y="petal_width", color="species", size="ukuran")

with st.expander("Tentang model dan hasil evaluasi"):
    st.markdown(
        """
**Artikel acuan:** Dani & Ginting (2024), *Comparison of Iris dataset classification with Gaussian naïve Bayes and decision tree algorithms*, IJECE vol. 14 no. 2.

**Hasil evaluasi SVM pada data imbalance** (Repeated Stratified K-Fold, 50 kali pengujian):

| Skenario | Accuracy | Recall versicolor |
|---|---|---|
| S0 – Tanpa penanganan | 96,09% | 57% |
| S1 – SMOTE | 98,82% | 92% |
| S2 – Class Weighting | **98,82%** | **96%** |

Model yang dipakai di aplikasi ini adalah **SVM + Class Weighting** karena memiliki accuracy tertinggi
dan paling baik mengenali kelas minoritas (versicolor).
"""
    )
