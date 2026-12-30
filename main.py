# ==============================================================
# KLASIFIKASI PENYAKIT TANAMAN PADI
# Machine Learning: HOG + Support Vector Machine (SVM)
# Dataset: Rice Leaf Diseases - UCI Repository
# IDE: Visual Studio Code
# ==============================================================

import argparse
import sys
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import joblib

from PIL import Image, UnidentifiedImageError
from skimage.feature import hog
from skimage.color import rgb2gray

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ==============================================================
# 1. KONFIGURASI
# ==============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"

MODEL_PATH = BASE_DIR / "Model_penyakit_padi.pkl"

VISUALIZATION_PATH = BASE_DIR / "visualisasi_dataset.png"

CONFUSION_PATH = BASE_DIR / "confusion_matrix.png"

IMAGE_SIZE = (128, 128)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

RANDOM_STATE = 42

TEST_SIZE = 0.25

CLASS_ALIASES = {
    "bacterialleafblight": "Bacterial leaf blight",
    "brownspot": "Brown spot",
    "leafsmut": "Leaf smut"
}


# ==============================================================
# 2. NORMALISASI NAMA FOLDER
# ==============================================================

def normalize_name(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


# ==============================================================
# 3. MEMERIKSA GAMBAR
# ==============================================================

def get_image_files(folder):

    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


# ==============================================================
# 4. MENEMUKAN FOLDER DATASET
# ==============================================================

def find_class_folders(dataset_dir):

    dataset_dir = Path(dataset_dir).expanduser().resolve()

    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Folder dataset tidak ditemukan: {dataset_dir}"
        )

    if not dataset_dir.is_dir():
        raise NotADirectoryError(
            f"Lokasi dataset bukan folder: {dataset_dir}"
        )

    found_classes = {}

    folders = [dataset_dir]
    folders.extend(
        folder for folder in dataset_dir.rglob("*")
        if folder.is_dir()
    )

    for folder in folders:

        folder_name = normalize_name(folder.name)

        if folder_name not in CLASS_ALIASES:
            continue

        class_name = CLASS_ALIASES[folder_name]

        image_files = get_image_files(folder)

        if image_files:

            found_classes.setdefault(class_name, [])
            found_classes[class_name].extend(image_files)

    missing = [
        name for name in CLASS_ALIASES.values()
        if name not in found_classes
    ]

    if missing:
        raise ValueError(
            "Dataset belum lengkap.\n"
            f"Kategori yang belum ditemukan: {missing}\n"
            "Periksa nama folder dataset."
        )

    return found_classes


# ==============================================================
# 5. MEMBACA DATASET
# ==============================================================

def load_dataset(dataset_dir):

    class_folders = find_class_folders(dataset_dir)

    images = []
    labels = []

    class_names = list(CLASS_ALIASES.values())

    print("\n" + "=" * 60)
    print("MEMBACA DATASET PENYAKIT TANAMAN PADI")
    print("=" * 60)

    for class_name in class_names:

        image_files = class_folders[class_name]

        print(f"\nKategori: {class_name}")
        print(f"Jumlah file: {len(image_files)}")

        valid_count = 0

        for image_path in image_files:

            try:
                with Image.open(image_path) as image:

                    image = image.convert("RGB")

                    images.append(image.copy())
                    labels.append(class_name)

                    valid_count += 1

            except (OSError, UnidentifiedImageError, ValueError) as error:

                print(f"Gambar dilewati: {image_path.name}")
                print(f"Alasan: {error}")

        print(f"Berhasil dibaca: {valid_count}")

        if valid_count < 3:
            raise ValueError(
                f"Kategori {class_name} memiliki kurang dari "
                "3 gambar valid."
            )

    labels = np.asarray(labels)

    print("\n" + "=" * 60)
    print("RINGKASAN DATASET")
    print("=" * 60)

    for class_name in class_names:

        count = int(np.sum(labels == class_name))

        print(f"{class_name}: {count} gambar")

    print(f"\nTotal gambar: {len(images)}")
    print(f"Jumlah kelas: {len(class_names)}")

    return images, labels, class_names


# ==============================================================
# 6. VISUALISASI DATASET
# ==============================================================

def visualize_dataset(images, labels, class_names):

    print("\nMembuat visualisasi dataset...")

    fig, axes = plt.subplots(
        len(class_names),
        3,
        figsize=(12, 10),
        squeeze=False
    )

    for row, class_name in enumerate(class_names):

        indices = np.where(labels == class_name)[0]

        for col in range(3):

            ax = axes[row, col]

            if col < len(indices):

                image_index = indices[col]

                ax.imshow(images[image_index])

                ax.set_title(
                    f"{class_name} - Contoh {col + 1}"
                )

            ax.axis("off")

    plt.suptitle(
        "Visualisasi Dataset Penyakit Tanaman Padi",
        fontsize=15
    )

    plt.tight_layout()

    plt.savefig(
        VISUALIZATION_PATH,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Visualisasi disimpan: {VISUALIZATION_PATH}")


# ==============================================================
# 7. EKSTRAKSI FITUR HOG
# ==============================================================

def extract_hog_features(image):

    image = image.convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS
    )

    image_array = np.asarray(
        image,
        dtype=np.uint8
    )

    gray_image = rgb2gray(image_array)

    features = hog(
        gray_image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False,
        feature_vector=True
    )

    return np.asarray(features, dtype=np.float32)


# ==============================================================
# 8. PREPROCESSING DATASET
# ==============================================================

def preprocess_dataset(images):

    print("\n" + "=" * 60)
    print("PREPROCESSING DAN EKSTRAKSI FITUR HOG")
    print("=" * 60)

    features = []

    total = len(images)

    for index, image in enumerate(images):

        feature = extract_hog_features(image)

        features.append(feature)

        print(
            f"\rMemproses gambar: {index + 1}/{total}",
            end="",
            flush=True
        )

    print()

    X = np.asarray(features, dtype=np.float32)

    print("\nPreprocessing berhasil.")
    print(f"Jumlah data: {X.shape[0]}")
    print(f"Jumlah fitur: {X.shape[1]}")

    return X


# ==============================================================
# 9. PEMBAGIAN DATA TRAINING DAN TESTING
# ==============================================================

def split_dataset(X, y):

    print("\n" + "=" * 60)
    print("PEMBAGIAN DATA TRAINING DAN TESTING")
    print("=" * 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(f"Data training: {len(X_train)}")
    print(f"Data testing : {len(X_test)}")

    return X_train, X_test, y_train, y_test


# ==============================================================
# 10. PELATIHAN MODEL SVM
# ==============================================================

def train_model(X_train, y_train):

    print("\n" + "=" * 60)
    print("PELATIHAN MODEL SUPPORT VECTOR MACHINE")
    print("=" * 60)

    _, counts = np.unique(
        y_train,
        return_counts=True
    )

    minimum_count = int(np.min(counts))

    cv_folds = min(3, minimum_count)

    if cv_folds < 2:
        raise ValueError(
            "Jumlah data training tidak cukup untuk "
            "cross-validation."
        )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "svc",
            SVC(
                kernel="rbf",
                class_weight="balanced"
            )
        )
    ])

    parameter_grid = {
        "svc__C": [0.1, 1, 10, 100],
        "svc__gamma": ["scale", "auto"]
    }

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        cv=cv_folds,
        scoring="f1_macro",
        n_jobs=-1,
        verbose=1
    )

    print(f"Cross-validation: {cv_folds} folds")
    print("\nMemulai pelatihan model...")

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    print("\nPelatihan berhasil!")

    print("Parameter terbaik:")
    print(grid_search.best_params_)

    print(
        "Skor cross-validation:",
        round(grid_search.best_score_, 4)
    )

    return best_model


# ==============================================================
# 11. EVALUASI MODEL
# ==============================================================

def evaluate_model(model, X_test, y_test, class_names):

    print("\n" + "=" * 60)
    print("EVALUASI MODEL")
    print("=" * 60)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    print(f"\nAccuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print(f"F1-Score  : {f1 * 100:.2f}%")

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=class_names,
            target_names=class_names,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=class_names
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=30,
        colorbar=False
    )

    plt.title("Confusion Matrix - Penyakit Tanaman Padi")
    plt.tight_layout()

    plt.savefig(
        CONFUSION_PATH,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nConfusion matrix disimpan: {CONFUSION_PATH}")

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1)
    }


# ==============================================================
# 12. MENYIMPAN MODEL
# ==============================================================

def save_model(model, class_names, metrics):

    model_data = {
        "model": model,
        "class_names": class_names,
        "image_size": IMAGE_SIZE,
        "feature_method": "HOG",
        "algorithm": "SVM",
        "metrics": metrics
    }

    joblib.dump(
        model_data,
        MODEL_PATH,
        compress=3
    )

    print("\n" + "=" * 60)
    print("MODEL BERHASIL DISIMPAN")
    print("=" * 60)

    print(f"Nama file : {MODEL_PATH.name}")
    print(f"Lokasi    : {MODEL_PATH}")
    print(f"Ukuran    : {MODEL_PATH.stat().st_size:,} bytes")


# ==============================================================
# 13. PREDIKSI GAMBAR BARU
# ==============================================================

def predict_image(image_path):

    image_path = Path(
        image_path
    ).expanduser().resolve()

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Gambar tidak ditemukan: {image_path}"
        )

    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(
            "Gunakan gambar JPG, JPEG, atau PNG."
        )

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Model belum tersedia. Jalankan main.py "
            "untuk melakukan training terlebih dahulu."
        )

    model_data = joblib.load(MODEL_PATH)

    model = model_data["model"]

    with Image.open(image_path) as image:

        image_copy = image.convert("RGB").copy()

    features = extract_hog_features(image_copy)

    prediction = model.predict(
        features.reshape(1, -1)
    )[0]

    print("\n" + "=" * 60)
    print("HASIL KLASIFIKASI PENYAKIT PADI")
    print("=" * 60)

    print(f"Nama gambar    : {image_path.name}")
    print(f"Hasil prediksi : {prediction}")

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.imshow(image_copy)

    ax.set_title(
        f"Hasil Prediksi: {prediction}"
    )

    ax.axis("off")

    plt.tight_layout()
    plt.show()
    plt.close(fig)

    return prediction


# ==============================================================
# 14. PROSES TRAINING LENGKAP
# ==============================================================

def train_pipeline(dataset_dir):

    print("\n" + "=" * 60)
    print("SISTEM KLASIFIKASI PENYAKIT TANAMAN PADI")
    print("METODE HOG + SUPPORT VECTOR MACHINE")
    print("=" * 60)

    images, labels, class_names = load_dataset(dataset_dir)

    visualize_dataset(
        images,
        labels,
        class_names
    )

    X = preprocess_dataset(images)

    X_train, X_test, y_train, y_test = split_dataset(
        X,
        labels
    )

    model = train_model(
        X_train,
        y_train
    )

    metrics = evaluate_model(
        model,
        X_test,
        y_test,
        class_names
    )

    save_model(
        model,
        class_names,
        metrics
    )

    print("\n" + "=" * 60)
    print("PROSES KLASIFIKASI SELESAI")
    print("=" * 60)

    print(f"Accuracy : {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision: {metrics['precision'] * 100:.2f}%")
    print(f"Recall   : {metrics['recall'] * 100:.2f}%")
    print(f"F1-Score : {metrics['f1_score'] * 100:.2f}%")


# ==============================================================
# 15. ARGUMEN PROGRAM
# ==============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Klasifikasi penyakit padi menggunakan HOG dan SVM."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default=str(DATASET_DIR),
        help="Lokasi folder dataset."
    )

    parser.add_argument(
        "--predict",
        type=str,
        default=None,
        help="Lokasi gambar untuk prediksi."
    )

    args = parser.parse_args()

    if args.predict:
        predict_image(args.predict)
    else:
        train_pipeline(Path(args.dataset))


# ==============================================================
# 16. MENJALANKAN PROGRAM
# ==============================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print("\nProgram dihentikan oleh pengguna.")
        sys.exit(0)

    except Exception as error:

        print("\n" + "=" * 60)
        print("PROGRAM TIDAK DAPAT DILANJUTKAN")
        print("=" * 60)

        print(f"\nPenyebab: {error}")

        print("\nPeriksa kembali dataset dan konfigurasi Python.")

        sys.exit(1)