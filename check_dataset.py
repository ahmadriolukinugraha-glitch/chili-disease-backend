import os

DATASET_DIR = 'dataset'
SPLITS = ['train', 'valid', 'test']

# Ambil daftar kelas dari folder train
train_path = os.path.join(DATASET_DIR, 'train')
if not os.path.exists(train_path):
    print("Folder dataset/train tidak ditemukan! Pastikan terminal berada di folder penyakit_cabe_2.")
    exit()

class_names = sorted([d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))])

print("\n" + "="*75)
print(f"{'NAMA KELAS (DISEASE)':<30} | {'TRAIN':<8} | {'VALID':<8} | {'TEST':<8} | {'TOTAL':<8}")
print("="*75)

totals = {'train': 0, 'valid': 0, 'test': 0, 'all': 0}

for cls in class_names:
    counts = {}
    row_total = 0
    for split in SPLITS:
        p = os.path.join(DATASET_DIR, split, cls)
        c = len(os.listdir(p)) if os.path.exists(p) else 0
        counts[split] = c
        totals[split] += c
        row_total += c
    
    totals['all'] += row_total
    print(f"{cls:<30} | {counts['train']:<8} | {counts['valid']:<8} | {counts['test']:<8} | {row_total:<8}")

print("="*75)
print(f"{'TOTAL GAMBAR':<30} | {totals['train']:<8} | {totals['valid']:<8} | {totals['test']:<8} | {totals['all']:<8}")
print("="*75)

if totals['all'] > 0:
    t_pct = round((totals['train'] / totals['all']) * 100, 2)
    v_pct = round((totals['valid'] / totals['all']) * 100, 2)
    ts_pct = round((totals['test'] / totals['all']) * 100, 2)
    print(f"\nRASIO PEMBAGIAN DATASET:")
    print(f"-> Train      : {totals['train']} gambar ({t_pct}%)")
    print(f"-> Validation : {totals['valid']} gambar ({v_pct}%)")
    print(f"-> Test       : {totals['test']} gambar ({ts_pct}%)")
    print(f"-> Total All  : {totals['all']} gambar (100%)\n")