import os
import shutil
import random

DATASET_DIR = 'dataset'
SPLITS = ['train', 'valid', 'test']

# 1. Kumpulkan semua gambar dari train, valid, test berdasarkan kelas
class_names = sorted([d for d in os.listdir(os.path.join(DATASET_DIR, 'train')) 
                     if os.path.isdir(os.path.join(DATASET_DIR, 'train', d))])

temp_all_data = {}

print("Memindai seluruh gambar...")
for cls in class_names:
    temp_all_data[cls] = []
    for split in SPLITS:
        split_path = os.path.join(DATASET_DIR, split, cls)
        if os.path.exists(split_path):
            files = [os.path.join(split_path, f) for f in os.listdir(split_path) 
                     if os.path.isfile(os.path.join(split_path, f))]
            temp_all_data[cls].extend(files)

# 2. Buat folder struktur baru dataset_new
NEW_DATASET_DIR = 'dataset_new'

for split in SPLITS:
    for cls in class_names:
        os.makedirs(os.path.join(NEW_DATASET_DIR, split, cls), exist_ok=True)

# 3. Pembagian ulang Stratified (80% Train, 10% Valid, 10% Test)
random.seed(42)  # Agar pembagian konsisten

print("Membagi ulang dataset (80:10:10)...")
for cls, files in temp_all_data.items():
    random.shuffle(files)
    total = len(files)
    
    train_end = int(total * 0.80)
    valid_end = train_end + int(total * 0.10)
    
    train_files = files[:train_end]
    valid_files = files[train_end:valid_end]
    test_files = files[valid_end:]
    
    for f in train_files:
        shutil.copy(f, os.path.join(NEW_DATASET_DIR, 'train', cls, os.path.basename(f)))
    for f in valid_files:
        shutil.copy(f, os.path.join(NEW_DATASET_DIR, 'valid', cls, os.path.basename(f)))
    for f in test_files:
        shutil.copy(f, os.path.join(NEW_DATASET_DIR, 'test', cls, os.path.basename(f)))

print("\nSukses! Dataset baru berhasil dibuat di folder 'dataset_new'.")
print("Silakan ganti/rename folder 'dataset_new' menjadi 'dataset', lalu latih ulang modelnya.")