# ==============================================================
# PEMERIKSAAN MODEL KLASIFIKASI PENYAKIT TANAMAN PADI
# File: Model_penyakit_padi.pkl
# Algoritma: HOG + Support Vector Machine (SVM)
# ==============================================================

import sys
from pathlib import Path

import joblib
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.svm import SVC


# ==============================================================
# 1. KONFIGURASI
# ==============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "Model_penyakit_padi.pkl"


# ==============================================================
# 2. MEMERIKSA KEBERADAAN FILE MODEL
# ==============================================================

def check_model():

    print("\n" + "=" * 65)
    print("PEMERIKSAAN MODEL PENYAKIT TANAMAN PADI")
    print("=" * 65)

    print("\n[1] MEMERIKSA FILE MODEL")

    print(f"Nama file : {MODEL_PATH.name}")
    print(f"Lokasi    : {MODEL_PATH}")

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "\nFile Model_penyakit_padi.pkl tidak ditemukan!\n"
            "Jalankan perintah berikut terlebih dahulu:\n"
            "python main.py"
        )

    print("Status    : FILE DITEMUKAN")


    # ==========================================================
    # 3. MEMERIKSA UKURAN FILE
    # ==========================================================

    print("\n[2] INFORMASI FILE MODEL")

    file_size = MODEL_PATH.stat().st_size

    print(f"Ukuran file: {file_size:,} bytes")

    print(
        f"Ukuran KB  : {file_size / 1024:.2f} KB"
    )


    # ==========================================================
    # 4. MEMUAT MODEL
    # ==========================================================

    print("\n[3] MEMUAT MODEL MACHINE LEARNING")

    try:

        model_data = joblib.load(MODEL_PATH)

    except Exception as error:

        raise RuntimeError(
            f"Model gagal dimuat: {error}"
        ) from error

    print("Status: MODEL BERHASIL DIMUAT")


    # ==========================================================
    # 5. MEMERIKSA STRUKTUR MODEL
    # ==========================================================

    print("\n[4] STRUKTUR MODEL")

    required_keys = [
        "model",
        "class_names",
        "image_size",
        "feature_method",
        "algorithm",
        "metrics"
    ]

    if not isinstance(model_data, dict):

        raise TypeError(
            "Format file model tidak sesuai. "
            "Model harus berupa dictionary."
        )

    for key in required_keys:

        if key not in model_data:

            raise KeyError(
                f"Informasi model tidak ditemukan: {key}"
            )

    model = model_data["model"]

    class_names = model_data["class_names"]

    image_size = model_data["image_size"]

    feature_method = model_data["feature_method"]

    algorithm = model_data["algorithm"]

    metrics = model_data["metrics"]


    # ==========================================================
    # 6. INFORMASI ALGORITMA
    # ==============================================================

    print("\n[5] INFORMASI ALGORITMA")

    print(f"Algoritma         : {algorithm}")
    print(f"Metode fitur      : {feature_method}")
    print(f"Ukuran gambar     : {image_size}")
    print(f"Jenis objek       : {type(model).__name__}")

    if not isinstance(model, Pipeline):

        raise TypeError(
            "Objek model bukan sklearn Pipeline."
        )

    if not isinstance(model.named_steps.get("svc"), SVC):

        raise TypeError(
            "Komponen SVM tidak ditemukan."
        )

    print("\nKomponen Pipeline:")

    for step_name, step_object in model.named_steps.items():

        print(
            f"- {step_name}: {type(step_object).__name__}"
        )


    # ==========================================================
    # 7. INFORMASI KELAS PENYAKIT PADI
    # ==============================================================

    print("\n[6] KATEGORI KLASIFIKASI")

    for index, class_name in enumerate(class_names, start=1):

        print(f"{index}. {class_name}")

    print(f"\nTotal kelas: {len(class_names)}")


    # ==========================================================
    # 8. INFORMASI FITUR SVM
    # ==============================================================

    print("\n[7] INFORMASI FITUR MODEL")

    svm_model = model.named_steps["svc"]

    print(
        f"Kernel SVM          : {svm_model.kernel}"
    )

    print(
        f"Parameter C         : {svm_model.C}"
    )

    print(
        f"Parameter gamma     : {svm_model.gamma}"
    )

    print(
        f"Jumlah support vector: {int(np.sum(svm_model.n_support_))}"
    )

    print(
        f"Jumlah fitur input  : {svm_model.n_features_in_}"
    )

    print(
        f"Jumlah fitur HOG    : {svm_model.n_features_in_}"
    )


    # ==========================================================
    # 9. HASIL EVALUASI MODEL
    # ==============================================================

    print("\n[8] HASIL EVALUASI MODEL")

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1_score"
    ]

    for metric_name in metric_names:

        if metric_name not in metrics:

            raise KeyError(
                f"Metrik {metric_name} tidak tersedia."
            )

        score = float(metrics[metric_name])

        print(
            f"{metric_name.capitalize():12s}: {score * 100:.2f}%"
        )


    # ==========================================================
    # 10. UJI PREDIKSI MODEL
    # ==============================================================

    print("\n[9] UJI FUNGSI PREDIKSI MODEL")

    feature_count = svm_model.n_features_in_

    # Data dummy hanya untuk memeriksa bahwa
    # model dapat menerima input dengan bentuk benar.
    # Hasilnya bukan diagnosis gambar nyata.

    dummy_features = np.zeros(
        (1, feature_count),
        dtype=np.float32
    )

    prediction = model.predict(dummy_features)

    print("Status prediksi   : BERHASIL")
    print(f"Output pengujian  : {prediction[0]}")

    print(
        "Catatan: output di atas hanya hasil pengujian "
        "data dummy, bukan hasil klasifikasi daun nyata."
    )


    # ==========================================================
    # 11. KESIMPULAN PEMERIKSAAN
    # ==============================================================

    print("\n" + "=" * 65)
    print("KESIMPULAN PEMERIKSAAN MODEL")
    print("=" * 65)

    print("1. File model berhasil ditemukan.")
    print("2. File model berhasil dibaca.")
    print("3. Struktur model berhasil diperiksa.")
    print("4. Algoritma HOG + SVM tersedia.")
    print("5. Informasi kategori penyakit tersedia.")
    print("6. Hasil evaluasi berhasil ditampilkan.")
    print("7. Fungsi prediksi model berhasil diuji.")

    print("\nMODEL PENYAKIT PADI SIAP DIGUNAKAN.")

    print("=" * 65)


# ==============================================================
# 12. MENJALANKAN PROGRAM
# ==============================================================

if __name__ == "__main__":

    try:

        check_model()

    except Exception as error:

        print("\n" + "=" * 65)
        print("PEMERIKSAAN MODEL GAGAL")
        print("=" * 65)

        print(f"\nPenyebab: {error}")

        sys.exit(1)