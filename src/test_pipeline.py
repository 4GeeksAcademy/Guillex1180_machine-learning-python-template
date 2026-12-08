#!/usr/bin/env python3
"""Prueba rápida del pipeline completo: carga, modelo, entrenamiento (1 step), guardado."""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
import time

print('✅ TensorFlow', tf.__version__)

# 1. Cargar datos
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
train_dir = os.path.join(BASE, 'data', 'dogs-vs-cats', 'train')
test_dir = os.path.join(BASE, 'data', 'dogs-vs-cats', 'test')

train_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    train_dir, target_size=(224,224), batch_size=32,
    class_mode='categorical', shuffle=True)
test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    test_dir, target_size=(224,224), batch_size=32,
    class_mode='categorical', shuffle=False)

# 2. Construir modelo (arquitectura exacta del README)
model = Sequential([
    EfficientNetB0(include_top=False, weights=None, input_shape=(224,224,3)),
    GlobalAveragePooling2D(),
    Dense(128, activation='relu'),
    Dense(2, activation='softmax')
])
model.compile(loss='categorical_crossentropy', optimizer=Adam(0.001), metrics=['accuracy'])
print('✅ Modelo construido — Parámetros:', f'{model.count_params():,}')

# 3. Forward pass (1 batch)
x, y = next(train_gen)
preds = model.predict(x, verbose=0)
print('✅ Forward pass — Shape:', preds.shape, '— Suma probs:', f'{preds[0].sum():.4f}')

# 4. Entrenar 1 step
print('🚀 Entrenando 1 step...')
start = time.time()
model.fit(train_gen, steps_per_epoch=1, epochs=1, verbose=0)
elapsed = time.time() - start
print(f'✅ 1 step completado en {elapsed:.1f}s')

# 5. Guardar
models_dir = os.path.join(BASE, 'models')
os.makedirs(models_dir, exist_ok=True)
model.save(os.path.join(models_dir, 'efficientnet_b0_final.keras'))
model.save(os.path.join(models_dir, 'efficientnet_b0_final.h5'))
print('✅ Modelo guardado en models/')

print()
print('🎉 PIPELINE COMPLETO VERIFICADO! 🎉')
print('   Dataset:', train_gen.samples, 'train /', test_gen.samples, 'test')
print('   Clases:', train_gen.class_indices)
print('   Params:', f'{model.count_params():,}')
print('   Arquitectura: EfficientNetB0→GlobalAvgPool→Dense128→Dense2')
