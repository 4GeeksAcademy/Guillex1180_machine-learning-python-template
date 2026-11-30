"""
Script de predicción para el modelo Perros vs Gatos.
Carga una imagen y predice si es perro o gato.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras


# ──────────────────────────────────────────────
# Configuración
# ──────────────────────────────────────────────
BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
MODEL_PATH = os.path.join(BASE_DIR, "models", "efficientnet_b0_final.keras")
# Alternativa H5
MODEL_PATH_H5 = os.path.join(BASE_DIR, "models", "efficientnet_b0_final.h5")
IMG_SIZE = (224, 224)
CLASS_NAMES = ["cat", "dog"]


def load_model_safe(paths):
    """Intenta cargar el modelo desde varias rutas posibles."""
    for path in paths:
        if os.path.exists(path):
            print(f"📦 Cargando modelo desde: {path}")
            return keras.models.load_model(path)
    raise FileNotFoundError(
        f"No se encontró el modelo en ninguna de estas rutas:\n"
        f"   {chr(10).join(paths)}"
    )


def predict_image(image_path, model):
    """
    Predice la clase de una imagen.
    
    Args:
        image_path: Ruta a la imagen.
        model: Modelo cargado.
    
    Returns:
        (clase_predicha, probabilidad, array_de_imagen)
    """
    # Cargar y preprocesar la imagen
    img = keras.preprocessing.image.load_img(image_path, target_size=IMG_SIZE)
    img_array = keras.preprocessing.image.img_to_array(img) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)  # (1, 224, 224, 3)

    # Predecir
    predictions = model.predict(img_batch, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class_idx]

    return CLASS_NAMES[predicted_class_idx], confidence, img_array


def main():
    print("=" * 50)
    print("🐱🐶 Clasificador Perros vs Gatos")
    print("=" * 50)

    # Cargar modelo
    model = load_model_safe([MODEL_PATH, MODEL_PATH_H5])
    print(f"   ✅ Modelo cargado correctamente.\n")

    # Si se pasa una ruta como argumento, predecir esa imagen
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        if not os.path.exists(image_path):
            print(f"❌ El archivo no existe: {image_path}")
            sys.exit(1)

        clase, confianza, img_array = predict_image(image_path, model)
        emoji = "🐱" if clase == "cat" else "🐶"

        # Mostrar resultado
        plt.figure(figsize=(6, 6))
        plt.imshow(img_array)
        plt.title(
            f"{emoji} {clase.upper()} ({confianza:.2%} de confianza)",
            fontsize=14
        )
        plt.axis("off")
        plt.tight_layout()
        plt.show()

        print(f"\n📊 Resultado:")
        print(f"   Imagen: {image_path}")
        print(f"   Predicción: {emoji} {clase.upper()}")
        print(f"   Confianza: {confianza:.2%}")

    else:
        # Probar con una imagen de ejemplo de cada clase
        print("🔍 No se especificó imagen. Probando con ejemplos de test...\n")

        for class_name in CLASS_NAMES:
            test_dir = os.path.join(BASE_DIR, "data", "dogs-vs-cats", "test", f"{class_name}s")
            if not os.path.exists(test_dir):
                print(f"   ⚠️  Directorio no encontrado: {test_dir}")
                continue

            test_files = os.listdir(test_dir)
            if not test_files:
                print(f"   ⚠️  No hay imágenes en: {test_dir}")
                continue

            sample = os.path.join(test_dir, test_files[0])
            clase, confianza, _ = predict_image(sample, model)
            emoji = "🐱" if clase == "cat" else "🐶"
            print(f"   {sample}")
            print(f"   → {emoji} {clase.upper()} ({confianza:.2%})\n")


if __name__ == "__main__":
    main()