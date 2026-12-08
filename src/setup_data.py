"""
Script de configuración del dataset Dogs vs Cats.

Descarga, extrae y organiza las imágenes en estructura train/test
para ser usado con ImageDataGenerator de Keras.

Uso:
    python src/setup_data.py

Requisitos:
    - wget o curl (para descargar)
    - unzip (para extraer)
    - ~1.2 GB de espacio libre
"""

import os
import random
import subprocess
import sys
import zipfile

# ──────────────────────────────────────────────
# Configuración
# ──────────────────────────────────────────────
BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(BASE_DIR, "data")
TARGET_DIR = os.path.join(DATA_DIR, "dogs-vs-cats")
TRAIN_DIR = os.path.join(TARGET_DIR, "train")
TEST_DIR = os.path.join(TARGET_DIR, "test")
SPLIT_RATIO = 0.8      # 80% train, 20% test
RANDOM_SEED = 42

DATASET_URL = "https://storage.googleapis.com/datascience-materials/dogs-vs-cats.zip"
ZIP_FILENAME = os.path.join(BASE_DIR, "dogs-vs-cats.zip")
EXTRACT_DIR = os.path.join(BASE_DIR, "dogs-vs-cats")

random.seed(RANDOM_SEED)


def run_step(step_name, func):
    """Ejecuta un paso con mensaje informativo."""
    print(f"\n{'=' * 60}")
    print(f"📌 {step_name}")
    print(f"{'=' * 60}")
    func()


def step_download():
    """Paso 1: Descargar el dataset."""
    if os.path.exists(EXTRACT_DIR):
        print("   ✅ El dataset ya existe, omitiendo descarga.")
        return

    if not os.path.exists(ZIP_FILENAME):
        print("   🌐 Descargando dataset desde Google Cloud Storage...")
        print(f"   URL: {DATASET_URL}")
        
        # Intentar con wget
        try:
            subprocess.run(
                ["wget", "-O", ZIP_FILENAME, DATASET_URL],
                check=True
            )
            print("   ✅ Descarga completada (wget)")
        except (subprocess.CalledProcessError, FileNotFoundError):
            # Fallback a curl
            try:
                subprocess.run(
                    ["curl", "-L", "-o", ZIP_FILENAME, DATASET_URL],
                    check=True
                )
                print("   ✅ Descarga completada (curl)")
            except (subprocess.CalledProcessError, FileNotFoundError):
                print("   ❌ Error: No se pudo descargar. Instala wget o curl.")
                sys.exit(1)
    else:
        print("   ✅ Archivo zip ya descargado.")


def step_extract():
    """Paso 2: Extraer el zip."""
    if os.path.exists(EXTRACT_DIR):
        print("   ✅ Dataset ya extraído, omitiendo.")
        return

    if not os.path.exists(ZIP_FILENAME):
        print("   ❌ No se encuentra el archivo zip. Ejecuta la descarga primero.")
        sys.exit(1)

    print("   📦 Extrayendo archivos... (puede tomar varios minutos)")
    with zipfile.ZipFile(ZIP_FILENAME, "r") as zf:
        zf.extractall(BASE_DIR)
    print(f"   ✅ Extraído en: {EXTRACT_DIR}")


def step_organize():
    """Paso 3: Organizar en train/test."""
    if os.path.exists(TRAIN_DIR) and os.path.exists(TEST_DIR):
        print("   ✅ Dataset ya organizado, omitiendo.")
        return

    src_dir = os.path.join(EXTRACT_DIR, "train")
    if not os.path.exists(src_dir):
        print(f"   ❌ No se encuentra el directorio de imágenes: {src_dir}")
        sys.exit(1)

    # Crear estructura de directorios
    for d in [
        os.path.join(TRAIN_DIR, "dogs"),
        os.path.join(TRAIN_DIR, "cats"),
        os.path.join(TEST_DIR, "dogs"),
        os.path.join(TEST_DIR, "cats"),
    ]:
        os.makedirs(d, exist_ok=True)

    # Listar y clasificar archivos
    files = [f for f in os.listdir(src_dir) if f.endswith(".jpg")]
    dogs = sorted([f for f in files if f.startswith("dog")])
    cats = sorted([f for f in files if f.startswith("cat")])

    random.shuffle(dogs)
    random.shuffle(cats)

    dog_split = int(SPLIT_RATIO * len(dogs))
    cat_split = int(SPLIT_RATIO * len(cats))

    splits = {
        TRAIN_DIR: {
            "dogs": dogs[:dog_split],
            "cats": cats[:cat_split],
        },
        TEST_DIR: {
            "dogs": dogs[dog_split:],
            "cats": cats[cat_split:],
        },
    }

    # Usar symlinks para no duplicar espacio
    print("   🔗 Creando estructura con symlinks...")
    for dest_dir, classes in splits.items():
        for class_name, filenames in classes.items():
            class_dir = os.path.join(dest_dir, class_name)
            for f in filenames:
                src = os.path.abspath(os.path.join(src_dir, f))
                dst = os.path.join(class_dir, f)
                if not os.path.exists(dst):
                    os.symlink(src, dst)

    # Mostrar resumen
    train_dogs = len(splits[TRAIN_DIR]["dogs"])
    train_cats = len(splits[TRAIN_DIR]["cats"])
    test_dogs = len(splits[TEST_DIR]["dogs"])
    test_cats = len(splits[TEST_DIR]["cats"])
    
    print(f"\n   📊 Resumen del split ({int(SPLIT_RATIO*100)}/{int((1-SPLIT_RATIO)*100)}):")
    print(f"      Train: {train_dogs} perros + {train_cats} gatos = {train_dogs + train_cats}")
    print(f"      Test:  {test_dogs} perros + {test_cats} gatos = {test_dogs + test_cats}")
    print(f"      Total: {train_dogs + train_cats + test_dogs + test_cats} imágenes")

    # Verificar symlinks rotos
    result = subprocess.run(
        ["find", TARGET_DIR, "-type", "l", "-xtype", "l"],
        capture_output=True, text=True, timeout=10
    )
    broken = [l for l in result.stdout.strip().split('\n') if l]
    if broken:
        print(f"\n   ⚠️  Se encontraron {len(broken)} symlinks rotos. Revisa el dataset.")
        print(f"      Ejemplo: {broken[0]}")
    else:
        print(f"   ✅ 0 symlinks rotos — todo correcto.")


def step_cleanup():
    """Paso 4: Limpiar zip (opcional)."""
    zip_path = os.path.join(BASE_DIR, "dogs-vs-cats.zip")
    if os.path.exists(zip_path):
        os.remove(zip_path)
        print("   🧹 Zip eliminado.")
    else:
        print("   ✅ No hay zip que limpiar.")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("🐱🐶 Configuración del Dataset Dogs vs Cats")
    print("=" * 60)

    run_step("Paso 1: Descargar dataset", step_download)
    run_step("Paso 2: Extraer archivos", step_extract)
    run_step("Paso 3: Organizar en train/test", step_organize)
    run_step("Paso 4: Limpiar", step_cleanup)

    print("\n" + "=" * 60)
    print("✅ ¡Dataset listo para usar!")
    print("=" * 60)
    print(f"\nEjecuta 'python src/train.py' para comenzar el entrenamiento.")
    print(f"O abre 'src/explore.ipynb' para el tutorial interactivo.")