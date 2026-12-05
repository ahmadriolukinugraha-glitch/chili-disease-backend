import os

# 1. Sembunyikan pesan log & peringatan optimasi CPU TensorFlow
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from data_augmentation import train_generator, val_generator

# 2. Gunakan Pre-trained Model MobileNetV2 (Transfer Learning)
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# Pembekuan layer dasar agar bobot awal pre-trained tidak terubah
base_model.trainable = False

# 3. Buat Arsitektur Top Layer Klasifikasi (8 Kelas)
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(128, activation='relu'),
    layers.Dense(8, activation='softmax')  # 8 output kelas sesuai dataset
])

# 4. Kompilasi Model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 5. Setup Callbacks (Gunakan format native .keras)
callbacks = [
    ModelCheckpoint(
        'best_chilli_model.keras',  # Menyimpan dengan format .keras resmi
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),
    EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )
]

# 6. Proses Pelatihan Model CNN
print("\n--- Memulai Pelatihan Model CNN ---")
epochs = 15
history = model.fit(
    train_generator,
    epochs=epochs,
    validation_data=val_generator,
    callbacks=callbacks
)

print("\nPelatihan selesai! Model terbaik berhasil disimpan sebagai 'best_chilli_model.keras'")