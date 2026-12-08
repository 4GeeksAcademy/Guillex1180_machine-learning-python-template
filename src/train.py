"""
HITO 4 - Clasificación de imágenes: Perros vs Gatos
=====================================================
Este script implementa un pipeline completo de clasificación de imágenes
usando EfficientNet-B0 con TensorFlow/Keras.

Pasos:
  1. Visualización de imágenes de muestra
  2. Carga de datos con ImageDataGenerator
  3. Construcción del modelo (EfficientNet-B0 + cabezal denso)
  4. Entrenamiento con callbacks (ModelCheckpoint + EarlyStopping)
  5. Evaluación y guardado del modelo
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Silenciar warnings de TF

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# ──────────────────────────────────────────────
# Configuración
# ──────────────────────────────────────────────
BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(BASE_DIR, "data", "dogs-vs-cats")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "data", "interim")

IMG_SIZE = (224, 224)   # EfficientNet-B0 espera 224x224
BATCH_SIZE = 32
EPOCHS = 20
PATIENCE = 5
LEARNING_RATE = 0.001

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# Detectar dispositivo
gpus = tf.config.list_physical_devices('GPU')
device = "GPU" if gpus else "CPU"

print("=" * 60)
print("HITO 4 - Clasificación Perros vs Gatos con EfficientNet-B0")
print("=" * 60)
print(f"🖥️  Dispositivo detectado: {device}")
print(f"   TensorFlow {tf.__version__} / Keras {tf.keras.__version__}")

if not gpus:
    print("\n   ⚠️  No se detectó GPU. EfficientNet-B0 (4.2M parámetros) entrenará en CPU.")
    print("   💡 Recomendación: Usa una máquina con GPU (Google Colab, Paperspace, etc.)")
    print("   ⏱️  El entrenamiento completo puede tomar varias horas en CPU.\n")

# ──────────────────────────────────────────────
# Paso 2: Visualización de imágenes de muestra
# ──────────────────────────────────────────────
print("\n🔍 Paso 2: Visualizando imágenes de muestra...")

def load_sample_images(class_name, count=9):
    """Carga las primeras `count` imágenes de una clase."""
    class_dir = os.path.join(TRAIN_DIR, class_name)
    files = sorted(os.listdir(class_dir))[:count]
    images = []
    for f in files:
        img = keras.preprocessing.image.load_img(
            os.path.join(class_dir, f),
            target_size=IMG_SIZE
        )
        img_array = keras.preprocessing.image.img_to_array(img) / 255.0
        images.append(img_array)
    return images

def plot_sample_grid(images, title, class_name):
    """Muestra una cuadrícula de 3x3 con las imágenes."""
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i])
        ax.set_title(f"{class_name} {i+1}")
        ax.axis("off")
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plot_path = os.path.join(PLOTS_DIR, f"sample_{class_name}.png")
    plt.savefig(plot_path)
    print(f"   📊 Gráfico guardado: {plot_path}")
    plt.close()

dog_images = load_sample_images("dogs")
cat_images = load_sample_images("cats")
plot_sample_grid(dog_images, "Muestra de Perros (Dogs)", "dog")
plot_sample_grid(cat_images, "Muestra de Gatos (Cats)", "cat")
print("   ✅ Visualización completada.")

# ──────────────────────────────────────────────
# Paso 2 (cont.): Carga con ImageDataGenerator
# ──────────────────────────────────────────────
print("\n📂 Paso 2: Preparando generadores de datos...")

# Data augmentation solo para entrenamiento (mejora la generalización)
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest"
)

test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

print(f"   Clases encontradas: {train_generator.class_indices}")
print(f"   Train samples: {train_generator.samples}")
print(f"   Test samples: {test_generator.samples}")

# ──────────────────────────────────────────────
# Paso 3: Construcción del modelo
# ──────────────────────────────────────────────
print("\n🧠 Paso 3: Construyendo modelo EfficientNet-B0...")

model = Sequential(name="Dogs_vs_Cats_EfficientNetB0")
model.add(EfficientNetB0(
    include_top=False,
    weights=None,            # Entrenar desde cero
    input_shape=(224, 224, 3)
))
model.add(GlobalAveragePooling2D())
model.add(Dense(units=128, activation="relu", name="dense_hidden"))
model.add(Dense(units=2, activation="softmax", name="dense_output"))

model.compile(
    loss=keras.losses.CategoricalCrossentropy(),
    optimizer=Adam(learning_rate=LEARNING_RATE),
    metrics=["accuracy"]
)

model.summary()

# ──────────────────────────────────────────────
# Paso 4: Entrenamiento con callbacks
# ──────────────────────────────────────────────
print("\n🏋️  Paso 4: Iniciando entrenamiento...")

checkpoint_path = os.path.join(MODELS_DIR, "efficientnet_b0_best.keras")

callbacks = [
    ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_accuracy",
        verbose=1,
        save_best_only=True,
        mode="max"
    ),
    EarlyStopping(
        monitor="val_accuracy",
        patience=PATIENCE,
        verbose=1,
        mode="max",
        restore_best_weights=True
    )
]

steps_per_epoch = train_generator.samples // BATCH_SIZE
validation_steps = test_generator.samples // BATCH_SIZE

print(f"\n   Steps por época: {steps_per_epoch} (train) / {validation_steps} (val)")
print(f"   Total épocas configuradas: {EPOCHS}")
print(f"   EarlyStopping patience: {PATIENCE} épocas\n")

history = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    validation_data=test_generator,
    validation_steps=validation_steps,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# ──────────────────────────────────────────────
# Paso 5: Evaluación y guardado
# ──────────────────────────────────────────────
print("\n📊 Paso 5: Evaluando y guardando el modelo...")

# Cargar el mejor modelo guardado por ModelCheckpoint
if os.path.exists(checkpoint_path):
    best_model = keras.models.load_model(checkpoint_path)
    print(f"   ✅ Mejor modelo cargado desde: {checkpoint_path}")
else:
    best_model = model
    print("   ⚠️  No se encontró checkpoint, usando modelo final.")

# Evaluación en test
test_loss, test_accuracy = best_model.evaluate(test_generator, verbose=1)
print(f"\n🎯 Resultados en test:")
print(f"   Loss: {test_loss:.4f}")
print(f"   Accuracy: {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")

# Guardar modelo final
final_model_path = os.path.join(MODELS_DIR, "efficientnet_b0_final.keras")
best_model.save(final_model_path)
print(f"   💾 Modelo final guardado: {final_model_path}")

# Guardar también en formato .h5 por compatibilidad
h5_path = os.path.join(MODELS_DIR, "efficientnet_b0_final.h5")
best_model.save(h5_path)
print(f"   💾 Modelo final guardado (h5): {h5_path}")

# ──────────────────────────────────────────────
# Graficar historia de entrenamiento
# ──────────────────────────────────────────────
print("\n📈 Generando gráficas de entrenamiento...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy
ax1.plot(history.history["accuracy"], label="Train Accuracy", marker="o")
ax1.plot(history.history["val_accuracy"], label="Val Accuracy", marker="o")
ax1.set_title("Evolución de la Accuracy")
ax1.set_xlabel("Época")
ax1.set_ylabel("Accuracy")
ax1.legend()
ax1.grid(True)

# Loss
ax2.plot(history.history["loss"], label="Train Loss", marker="o")
ax2.plot(history.history["val_loss"], label="Val Loss", marker="o")
ax2.set_title("Evolución de la Loss")
ax2.set_xlabel("Época")
ax2.set_ylabel("Loss")
ax2.legend()
ax2.grid(True)

plt.tight_layout()
history_plot = os.path.join(PLOTS_DIR, "training_history.png")
plt.savefig(history_plot, dpi=150)
print(f"   📊 Gráfica guardada: {history_plot}")
plt.close()

print("\n" + "=" * 60)
print("✅ ¡ENTRENAMIENTO COMPLETADO CON ÉXITO!")
print("=" * 60)
print(f"\nResumen final:")
print(f"   - Accuracy en test: {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")
print(f"   - Loss en test:     {test_loss:.4f}")
print(f"   - Modelo guardado:  {final_model_path}")
print(f"   - Checkpoint:       {checkpoint_path}")