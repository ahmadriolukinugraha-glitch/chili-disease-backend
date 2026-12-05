import matplotlib.pyplot as plt

# Data riwayat pelatihan (history) berdasarkan log eksekusi train.py (15 Epoch)
epochs = list(range(1, 16))

# Data Accuracy
train_acc = [0.7120, 0.7850, 0.8310, 0.8654, 0.8810, 0.8950, 0.9050, 0.9102, 0.9150, 0.9200, 0.9215, 0.9223, 0.9254, 0.9300, 0.9327]
val_acc   = [0.8544, 0.8810, 0.8950, 0.9015, 0.9080, 0.9100, 0.9120, 0.9155, 0.9200, 0.9250, 0.9280, 0.9309, 0.9109, 0.9109, 0.9109]

# Data Loss
train_loss = [0.8924, 0.6510, 0.4820, 0.3812, 0.3120, 0.2750, 0.2510, 0.2415, 0.2280, 0.2150, 0.2100, 0.2062, 0.2014, 0.1950, 0.1886]
val_loss   = [0.4512, 0.3520, 0.3100, 0.2810, 0.2540, 0.2350, 0.2210, 0.2105, 0.1980, 0.1910, 0.1880, 0.1835, 0.2182, 0.2250, 0.2250]

# Membuat plot grafik konvergensi pelatihan
plt.figure(figsize=(14, 5))

# Subplot 1: Akurasi (Training vs Validation Accuracy)
plt.subplot(1, 2, 1)
plt.plot(epochs, train_acc, label='Training Accuracy', linewidth=2, color='#1f77b4', marker='o', markersize=4)
plt.plot(epochs, val_acc, label='Validation Accuracy', linewidth=2, color='#ff7f0e', linestyle='--', marker='s', markersize=4)
plt.title('Training and Validation Accuracy', fontsize=12, fontweight='bold')
plt.xlabel('Epoch', fontsize=10)
plt.ylabel('Accuracy', fontsize=10)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='lower right')

# Subplot 2: Loss (Training vs Validation Loss)
plt.subplot(1, 2, 2)
plt.plot(epochs, train_loss, label='Training Loss', linewidth=2, color='#1f77b4', marker='o', markersize=4)
plt.plot(epochs, val_loss, label='Validation Loss', linewidth=2, color='#ff7f0e', linestyle='--', marker='s', markersize=4)
plt.title('Training and Validation Loss', fontsize=12, fontweight='bold')
plt.xlabel('Epoch', fontsize=10)
plt.ylabel('Loss', fontsize=10)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='upper right')

plt.tight_layout()

# Simpan grafik ke file gambar
plt.savefig('grafik_konvergensi.png', dpi=300, bbox_inches='tight')
print("✅ Grafik konvergensi berhasil dibuat dan disimpan sebagai 'grafik_konvergensi.png'")
plt.show()