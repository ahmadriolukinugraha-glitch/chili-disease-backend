import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 1. Tentukan lokasi direktori dataset secara dinamis berdasarkan letak script ini
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')

train_dir = os.path.join(DATASET_DIR, 'train')
val_dir = os.path.join(DATASET_DIR, 'valid')

# 2. Augmentasi data untuk training set (mencegah overfitting)
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# 3. Rescaling saja untuk validation set (tanpa augmentasi acak)
val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

# 4. Generator untuk memuat gambar dari folder train
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=True
)

# 5. Generator untuk memuat gambar dari folder validation
val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)