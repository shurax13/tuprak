import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Tarif Taksi NYC 2019",
    page_icon="🚕",
    layout="wide",
)

MODEL_PATH = Path("model_taxis_pipeline.pkl")
METADATA_PATH = Path("model_metadata.json")

# Nilai default terverifikasi dari Tugas Praktikum 5 (digunakan jika metadata JSON tidak ada)
DEFAULT_METADATA = {
    "dataset": "taxis_nyc_2019.csv",
    "rows_after_cleaning": 6309,
    "train_rows": 5047,
    "test_rows": 1262,
    "algorithm": "Linear Regression (Multiple Linear Regression Pipeline)",
    "preprocessing": "StandardScaler (numerik) + OneHotEncoder (kategorikal)",
    "numeric_features": ["passengers", "distance", "duration_min"],
    "categorical_features": [
        "color",
        "payment",
        "pickup_borough",
        "dropoff_borough",
    ],
    "categories": {
        "color": ["green", "yellow"],
        "payment": ["cash", "credit card"],
        "pickup_borough": ["Bronx", "Brooklyn", "Manhattan", "Queens"],
        "dropoff_borough": [
            "Bronx",
            "Brooklyn",
            "Manhattan",
            "Queens",
            "Staten Island",
        ],
    },
    "target": "total",
    "metrics_mlr": {"r2": 0.9271, "mae": 1.7096, "rmse": 3.3589},
    "metrics_slr": {"r2": 0.8796, "mae": 2.7992, "rmse": 4.3164},
    "library_versions": {
        "scikit-learn": "1.8.0",
        "pandas": "2.2.3",
        "joblib": "1.5.3",
    },
}


@st.cache_resource
def load_model(path: Path):
    """Memuat pipeline model dari file joblib dengan caching."""
    if not path.exists():
        raise FileNotFoundError(
            f"File model '{path}' tidak ditemukan. Pastikan model_taxis_pipeline.pkl "
            "berada di direktori yang sama dengan app.py."
        )
    return joblib.load(path)


@st.cache_data
def load_metadata(path: Path) -> dict:
    """Memuat metadata model jika tersedia, atau gunakan metadata default Tuprak 5."""
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return DEFAULT_METADATA
    return DEFAULT_METADATA


def validate_inputs(
    passengers: int,
    distance: float,
    duration_min: float,
    color: str,
    payment: str,
    pickup_borough: str,
    dropoff_borough: str,
) -> list[str]:
    """Memvalidasi seluruh input pengguna sebelum dikirim ke model."""
    errors = []
    if passengers < 1 or passengers > 6:
        errors.append("Jumlah penumpang harus berada di antara 1 sampai 6 orang.")
    if distance <= 0:
        errors.append("Jarak tempuh (mil) harus lebih besar dari 0.")
    if distance > 100:
        errors.append("Jarak tempuh melebihi batas wajar (maksimal 100 mil).")
    if duration_min <= 0:
        errors.append("Durasi perjalanan (menit) harus lebih besar dari 0.")
    if duration_min > 300:
        errors.append("Durasi perjalanan melebihi batas wajar (maksimal 300 menit).")
    if not all([color, payment, pickup_borough, dropoff_borough]):
        errors.append("Semua pilihan atribut kategorikal wajib diisi.")
    return errors


def render_model_charts(metadata: dict, current_input: dict | None = None, model=None):
    """Menampilkan visualisasi evaluasi model dan simulasi pengaruh jarak terhadap tarif."""
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.subheader("Perbandingan Metrik SLR vs MLR")
        mlr = metadata.get("metrics_mlr", DEFAULT_METADATA["metrics_mlr"])
        slr = metadata.get("metrics_slr", DEFAULT_METADATA["metrics_slr"])

        labels = ["R² Score", "MAE ($)", "RMSE ($)"]
        slr_vals = [slr["r2"], slr["mae"], slr["rmse"]]
        mlr_vals = [mlr["r2"], mlr["mae"], mlr["rmse"]]

        x = np.arange(len(labels))
        width = 0.35

        fig, ax = plt.subplots(figsize=(6, 4))
        rects1 = ax.bar(x - width / 2, slr_vals, width, label="SLR (1 fitur)", color="#94a3b8")
        rects2 = ax.bar(x + width / 2, mlr_vals, width, label="MLR (7 fitur)", color="#2563eb")

        ax.set_ylabel("Nilai Metrik")
        ax.set_title("Evaluasi Model pada Data Uji (20%)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        for rect in rects1 + rects2:
            h = rect.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_chart2:
        st.subheader("Simulasi Pengaruh Jarak terhadap Tarif")
        if model is not None and current_input is not None:
            distances = np.linspace(0.5, 20.0, 40)
            sim_df = pd.DataFrame(
                [
                    {
                        **current_input,
                        "distance": float(d),
                    }
                    for d in distances
                ]
            )
            preds = np.maximum(model.predict(sim_df), 0.0)

            fig2, ax2 = plt.subplots(figsize=(6, 4))
            ax2.plot(distances, preds, color="#16a34a", linewidth=2.5, label="Estimasi Tarif (MLR)")
            ax2.scatter(
                [current_input["distance"]],
                [max(float(model.predict(pd.DataFrame([current_input]))[0]), 0.0)],
                color="#dc2626",
                s=70,
                zorder=5,
                label="Input Anda",
            )
            ax2.set_xlabel("Jarak Tempuh (mil)")
            ax2.set_ylabel("Estimasi Tarif Total (USD)")
            ax2.set_title("Sensitivitas Tarif terhadap Jarak Perjalanan")
            ax2.legend()
            ax2.grid(True, linestyle="--", alpha=0.4)
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)
        else:
            st.info("Grafik simulasi akan aktif setelah file model berhasil dimuat.")


# --- HEADER ---
st.title("🚕 Prediksi Tarif Taksi NYC 2019")
st.caption(
    "Tugas Praktikum Modul 10 — Deployment Model Regresi Linear Berganda (Pipeline Joblib + Streamlit)"
)

metadata = load_metadata(METADATA_PATH)

# --- LOAD MODEL DENGAN ERROR HANDLING ---
model = None
model_error = None
try:
    model = load_model(MODEL_PATH)
except FileNotFoundError as e:
    model_error = str(e)
except Exception as e:
    model_error = f"Gagal memuat model pipeline: {e}"

if model_error:
    st.error(f"⚠️ **Error Memuat Model:** {model_error}")
    st.info(
        "Jalankan `train_model.py` atau notebook Colab terlebih dahulu untuk menghasilkan "
        "`model_taxis_pipeline.pkl`, lalu simpan di folder yang sama dengan `app.py`."
    )

# --- SIDEBAR INFORMASI MODEL ---
with st.sidebar:
    st.header("ℹ️ Informasi Model")
    st.markdown(f"**Algoritma:** {metadata['algorithm']}")
    st.markdown(f"**Dataset:** `{metadata['dataset']}`")
    st.markdown(
        f"**Data Bersih:** {metadata['rows_after_cleaning']:,} baris "
        f"(Latih: {metadata['train_rows']:,} | Uji: {metadata['test_rows']:,})"
    )
    st.markdown(f"**Preprocessing:** {metadata['preprocessing']}")

    mlr_metrics = metadata["metrics_mlr"]
    st.divider()
    st.subheader("Metrik Evaluasi (MLR)")
    st.metric("R² Score", f"{mlr_metrics['r2']:.4f}")
    st.metric("MAE", f"${mlr_metrics['mae']:.4f}")
    st.metric("RMSE", f"${mlr_metrics['rmse']:.4f}")

    st.divider()
    st.subheader("Versi Library")
    for lib, ver in metadata.get("library_versions", {}).items():
        st.caption(f"- `{lib}`: **{ver}**")

# --- FORM INPUT (7 ATRIBUT) ---
st.header("Masukkan Detail Perjalanan")

cats = metadata.get("categories", DEFAULT_METADATA["categories"])

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Atribut Numerik")
        distance = st.number_input(
            "Jarak Tempuh (mil)",
            min_value=0.0,
            max_value=150.0,
            value=3.5,
            step=0.1,
            help="Jarak perjalanan taksi dalam satuan mil (harus > 0).",
        )
        duration_min = st.number_input(
            "Durasi Perjalanan (menit)",
            min_value=0.0,
            max_value=400.0,
            value=15.0,
            step=0.5,
            help="Estimasi lama perjalanan dalam menit (harus > 0).",
        )
        passengers = st.number_input(
            "Jumlah Penumpang",
            min_value=1,
            max_value=6,
            value=2,
            step=1,
            help="Jumlah penumpang dalam satu perjalanan (1–6 orang).",
        )

    with col2:
        st.subheader("Atribut Kategorikal")
        color = st.radio(
            "Jenis/Warna Taksi",
            options=cats["color"],
            index=cats["color"].index("yellow") if "yellow" in cats["color"] else 0,
            horizontal=True,
        )
        payment = st.radio(
            "Metode Pembayaran",
            options=cats["payment"],
            index=cats["payment"].index("credit card")
            if "credit card" in cats["payment"]
            else 0,
            horizontal=True,
        )
        pickup_borough = st.selectbox(
            "Wilayah Jemput (Pickup Borough)",
            options=cats["pickup_borough"],
            index=cats["pickup_borough"].index("Manhattan")
            if "Manhattan" in cats["pickup_borough"]
            else 0,
        )
        dropoff_borough = st.selectbox(
            "Wilayah Tujuan (Dropoff Borough)",
            options=cats["dropoff_borough"],
            index=cats["dropoff_borough"].index("Manhattan")
            if "Manhattan" in cats["dropoff_borough"]
            else 0,
        )

    submitted = st.form_submit_button("🔍 Prediksi Tarif", use_container_width=True, type="primary")

current_input = {
    "passengers": int(passengers),
    "distance": float(distance),
    "duration_min": float(duration_min),
    "color": color,
    "payment": payment,
    "pickup_borough": pickup_borough,
    "dropoff_borough": dropoff_borough,
}

# --- PROSES PREDIKSI ---
if submitted:
    validation_errors = validate_inputs(**current_input)

    if validation_errors:
        for err in validation_errors:
            st.warning(f"⚠️ {err}")
    elif model is None:
        st.error("Prediksi tidak dapat dilakukan karena file model belum tersedia.")
    else:
        try:
            input_df = pd.DataFrame([current_input])
            raw_pred = float(model.predict(input_df)[0])
            final_pred = max(raw_pred, 0.0)

            st.success("✅ Prediksi berhasil dihitung!")
            res_col1, res_col2, res_col3 = st.columns(3)
            with res_col1:
                st.metric("Estimasi Tarif Total (USD)", f"${final_pred:,.2f}")
            with res_col2:
                st.metric("Tarif per Mil", f"${final_pred / distance:,.2f}/mil")
            with res_col3:
                st.metric("Toleransi Error (MAE)", f"± ${metadata['metrics_mlr']['mae']:.2f}")

            if raw_pred < 0:
                st.info(
                    "Catatan: nilai mentah prediksi bernilai negatif sehingga disesuaikan "
                    "ke batas minimum $0.00."
                )

            with st.expander("Lihat Ringkasan Input"):
                st.dataframe(input_df, use_container_width=True, hide_index=True)

        except Exception as e:
            st.error(f"❌ Terjadi kegagalan saat melakukan prediksi: {e}")

# --- VISUALISASI ---
st.divider()
st.header("📊 Evaluasi & Visualisasi Model")
render_model_charts(metadata, current_input=current_input, model=model)
