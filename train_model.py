import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["passengers", "distance", "duration_min"]
CATEGORICAL_FEATURES = ["color", "payment", "pickup_borough", "dropoff_borough"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "total"


def load_and_clean_data(csv_path: str = "taxis_nyc_2019.csv") -> pd.DataFrame:
    """Membaca dan membersihkan dataset taxis_nyc_2019.csv sesuai Tugas Praktikum 5."""
    path = Path(csv_path)
    if path.exists():
        df = pd.read_csv(path)
    else:
        raise FileNotFoundError(
            f"File dataset '{csv_path}' tidak ditemukan. "
            "Letakkan taxis_nyc_2019.csv di folder yang sama dengan script ini."
        )

    df_clean = df.dropna().copy()
    df_clean["pickup"] = pd.to_datetime(df_clean["pickup"])
    df_clean["dropoff"] = pd.to_datetime(df_clean["dropoff"])
    df_clean["duration_min"] = (
        df_clean["dropoff"] - df_clean["pickup"]
    ).dt.total_seconds() / 60.0

    # Filter nilai anomali
    df_clean = df_clean[
        (df_clean["distance"] > 0)
        & (df_clean["total"] > 0)
        & (df_clean["duration_min"] > 0)
    ].copy()

    return df_clean


def build_pipeline() -> Pipeline:
    """Membuat satu pipeline berisi preprocessing dan model LinearRegression."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def main():
    print("=== Training Pipeline Regresi Tarif Taksi NYC 2019 ===")
    print(f"scikit-learn : {sklearn.__version__}")
    print(f"pandas       : {pd.__version__}")
    print(f"numpy        : {np.__version__}")
    print(f"joblib       : {joblib.__version__}")

    df_clean = load_and_clean_data("taxis_nyc_2019.csv")
    print(f"\nJumlah data setelah pembersihan: {len(df_clean)} baris")

    X = df_clean[ALL_FEATURES]
    y = df_clean[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Model pembanding: SLR (distance saja)
    slr_pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )
    slr_pipe.fit(X_train[["distance"]], y_train)
    y_pred_slr = slr_pipe.predict(X_test[["distance"]])

    slr_metrics = {
        "r2": round(float(r2_score(y_test, y_pred_slr)), 4),
        "mae": round(float(mean_absolute_error(y_test, y_pred_slr)), 4),
        "rmse": round(float(mean_squared_error(y_test, y_pred_slr) ** 0.5), 4),
    }

    # Model utama: Pipeline MLR (7 fitur)
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    y_pred_mlr = pipeline.predict(X_test)

    mlr_metrics = {
        "r2": round(float(r2_score(y_test, y_pred_mlr)), 4),
        "mae": round(float(mean_absolute_error(y_test, y_pred_mlr)), 4),
        "rmse": round(float(mean_squared_error(y_test, y_pred_mlr) ** 0.5), 4),
    }

    print("\n--- Evaluasi Model (Data Uji 20%) ---")
    print(f"SLR -> R2: {slr_metrics['r2']}, MAE: ${slr_metrics['mae']}, RMSE: ${slr_metrics['rmse']}")
    print(f"MLR -> R2: {mlr_metrics['r2']}, MAE: ${mlr_metrics['mae']}, RMSE: ${mlr_metrics['rmse']}")

    # Simpan pipeline dengan joblib
    model_filename = "model_taxis_pipeline.pkl"
    joblib.dump(pipeline, model_filename)
    print(f"\nPipeline berhasil disimpan ke: {model_filename}")

    # Simpan metadata & versi library untuk ditampilkan di Streamlit
    categories = {
        col: sorted(df_clean[col].astype(str).unique().tolist())
        for col in CATEGORICAL_FEATURES
    }
    metadata = {
        "dataset": "taxis_nyc_2019.csv",
        "rows_after_cleaning": int(len(df_clean)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "algorithm": "Linear Regression (Multiple Linear Regression Pipeline)",
        "preprocessing": "StandardScaler (numerik) + OneHotEncoder(drop='first', handle_unknown='ignore') (kategorikal)",
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categories": categories,
        "target": TARGET_COL,
        "metrics_mlr": mlr_metrics,
        "metrics_slr": slr_metrics,
        "library_versions": {
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }
    with open("model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print("Metadata berhasil disimpan ke: model_metadata.json")

    # Uji muat ulang & prediksi contoh
    loaded_pipeline = joblib.load(model_filename)
    sample = pd.DataFrame(
        [
            {
                "passengers": 2,
                "distance": 3.5,
                "duration_min": 15.0,
                "color": "yellow",
                "payment": "credit card",
                "pickup_borough": "Manhattan",
                "dropoff_borough": "Manhattan",
            }
        ]
    )
    pred = float(loaded_pipeline.predict(sample)[0])
    print(f"\nPrediksi sampel uji (Tuprak 5): ${pred:.2f}")


if __name__ == "__main__":
    main()
