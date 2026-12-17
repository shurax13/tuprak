# Prediksi Tarif Taksi NYC 2019 (Streamlit Deployment)

Proyek ini merupakan implementasi **Tugas Praktikum Modul 10 — Model Deployment dengan Streamlit** menggunakan dataset dan pemodelan regresi dari **Tugas Praktikum ke-5** (`taxis_nyc_2019.csv`).

## Deskripsi Proyek

Aplikasi web berbasis Streamlit ini memprediksi total biaya perjalanan taksi di New York City (`total` dalam USD) menggunakan model **Multiple Linear Regression (MLR)** yang dibungkus dalam satu `Pipeline` (`StandardScaler` + `OneHotEncoder` + `LinearRegression`) dan diserialisasi menggunakan `joblib`.

### Fitur Utama Aplikasi
- **7 Atribut Input** (3 numerik + 4 kategorikal menggunakan `number_input`, `radio`, dan `selectbox`).
- **Model Caching** menggunakan `@st.cache_resource` dan `@st.cache_data` agar aplikasi responsif.
- **Validasi Input & Penanganan Error** untuk mencegah input tidak valid (jarak/durasi ≤ 0, nilai ekstrem) serta menangani kondisi file model tidak ditemukan atau kegagalan prediksi.
- **Informasi Model & Visualisasi** menampilkan algoritma, dataset, metrik evaluasi (R², MAE, RMSE), versi library, grafik perbandingan SLR vs MLR, dan simulasi pengaruh jarak terhadap tarif.

## Struktur Proyek

```text
.
├── app.py                            # Aplikasi utama Streamlit
├── train_model.py                    # Script pelatihan & serialisasi pipeline (lokal)
├── training_model_taxis_colab.ipynb  # Notebook pelatihan siap pakai (Google Colab)
├── model_taxis_pipeline.pkl          # File pipeline model hasil joblib.dump()
├── model_metadata.json               # Metadata, metrik evaluasi, dan versi library
├── requirements.txt                  # Daftar library & versi yang sesuai
├── LAPORAN_PENGUJIAN.md              # Tabel skenario pengujian aplikasi online
└── README.md                         # Dokumentasi proyek
```

## Keterangan Model & Dataset

- **Dataset:** `taxis_nyc_2019.csv` (6.433 baris awal → 6.309 baris setelah pembersihan missing value & anomali).
- **Target:** `total` (Total biaya perjalanan dalam USD).
- **Fitur yang Digunakan (7 fitur non-leakage):**
  - Numerik: `distance` (mil), `duration_min` (menit), `passengers` (orang).
  - Kategorikal: `color` (`green`, `yellow`), `payment` (`cash`, `credit card`), `pickup_borough` (`Bronx`, `Brooklyn`, `Manhattan`, `Queens`), `dropoff_borough` (`Bronx`, `Brooklyn`, `Manhattan`, `Queens`, `Staten Island`).
- **Pembagian Data:** 80% data latih, 20% data uji (`random_state=42`).
- **Metrik Evaluasi (berdasarkan Tugas Praktikum 5):**

| Metrik | SLR (1 fitur: `distance`) | MLR (7 fitur) |
| :--- | ---: | ---: |
| R² Score | 0.8796 | **0.9271** |
| MAE (USD) | \$2.7992 | **\$1.7096** |
| RMSE (USD) | \$4.3164 | **\$3.3589** |

## Cara Menjalankan di Lokal

1. Pastikan Python 3.10+ sudah terpasang, lalu install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jika `model_taxis_pipeline.pkl` belum tersedia, jalankan training terlebih dahulu (pastikan `taxis_nyc_2019.csv` ada di folder yang sama) atau jalankan `training_model_taxis_colab.ipynb` di Google Colab:
   ```bash
   python train_model.py
   ```
3. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```

## Panduan Deployment ke Streamlit Community Cloud

1. Buat repository **publik** baru di GitHub dan unggah seluruh file proyek (`app.py`, `model_taxis_pipeline.pkl`, `model_metadata.json`, `requirements.txt`, `README.md`).
2. Buka [Streamlit Community Cloud](https://share.streamlit.io/) dan login dengan akun GitHub.
3. Klik **Create app** → pilih repository GitHub Anda, branch `main`, dan main file path `app.py`.
4. Klik **Deploy!** dan tunggu hingga aplikasi aktif di URL `https://<nama-aplikasi>.streamlit.app`.

## Versi Library Utama

- `scikit-learn==1.8.0`
- `pandas==2.2.3`
- `joblib==1.5.3`
- `streamlit==1.44.1`
- `numpy==2.1.3`
- `matplotlib==3.10.1`
