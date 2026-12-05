import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

# Configuration
TEST_DIR = 'dataset/test'
MODEL_PATH = 'best_chilli_model.keras'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

print("Memuat model terbaik...")
model = tf.keras.models.load_model(MODEL_PATH)

# Test Data Generator (Hanya Rescaling)
test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False # PENTING: Jangan dishuffle agar label sesuai
)

# 1. Evaluasi Loss & Accuracy
print("\n--- Evaluasi pada Test Set ---")
test_loss, test_acc = model.evaluate(test_generator)
print(f"Test Accuracy : {test_acc * 100:.2f}%")
print(f"Test Loss     : {test_loss:.4f}")

# 2. Prediksi Semua Gambar Test
predictions = model.predict(test_generator)
y_pred = np.argmax(predictions, axis=1)
y_true = test_generator.classes
class_names = list(test_generator.class_indices.keys())

# 3. Print Classification Report (Precision, Recall, F1-Score)
print("\n--- Classification Report ---")
print(classification_report(y_true, y_pred, target_names=class_names))

# 4. Plot Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)
plt.title('Confusion Matrix - Deteksi Penyakit Cabe')
plt.xlabel('Prediksi Model')
plt.ylabel('Label Asli (Ground Truth)')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

# Simpan hasil grafik confusion matrix ke file
plt.savefig('confusion_matrix.png')
print("\nGrafik confusion matrix berhasil disimpan sebagai 'confusion_matrix.png'")
plt.show()