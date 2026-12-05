import os
import optuna
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import optuna.visualization.matplotlib as vis_mpl

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# 1. Membaca path folder dataset secara otomatis di C lokal
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VALID_DIR = os.path.join(DATASET_DIR, "valid")
TEST_DIR  = os.path.join(DATASET_DIR, "test")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_gen = datagen.flow_from_directory(TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='sparse', shuffle=False)
valid_gen = datagen.flow_from_directory(VALID_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='sparse', shuffle=False)
test_gen  = datagen.flow_from_directory(TEST_DIR,  target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='sparse', shuffle=False)

class_names = list(train_gen.class_indices.keys())
print("\nKelas terdeteksi:", class_names)

# 2. Ekstraksi fitur citra daun cabai menggunakan MobileNetV2
print("\nMengekstrak fitur citra menggunakan MobileNetV2...")
feature_extractor = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(224, 224, 3))

X_train_part = feature_extractor.predict(train_gen, verbose=1)
y_train_part = train_gen.classes

X_valid_part = feature_extractor.predict(valid_gen, verbose=1)
y_valid_part = valid_gen.classes

# Gabungkan train + valid (6.079 citra) untuk 5-Fold Cross-Validation
# Data test (676 citra) dikunci murni untuk evaluasi akhir
X_train_cv = np.vstack([X_train_part, X_valid_part])
y_train_cv = np.concatenate([y_train_part, y_valid_part])

X_test = feature_extractor.predict(test_gen, verbose=1)
y_test = test_gen.classes

print(f"\nTotal Data Training CV : {X_train_cv.shape[0]} citra | Fitur: {X_train_cv.shape[1]}")
print(f"Total Data Testing     : {X_test.shape[0]} citra")

# 3. Model Baseline (Random Forest Default)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
baseline_rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)

base_cv_scores = cross_val_score(baseline_rf, X_train_cv, y_train_cv, cv=cv, scoring="accuracy", n_jobs=-1)
base_cv_mean = base_cv_scores.mean()

baseline_rf.fit(X_train_cv, y_train_cv)
y_pred_base = baseline_rf.predict(X_test)

base_acc  = accuracy_score(y_test, y_pred_base)
base_prec = precision_score(y_test, y_pred_base, average="weighted")
base_rec  = recall_score(y_test, y_pred_base, average="weighted")
base_f1   = f1_score(y_test, y_pred_base, average="weighted")

print("\n=== 1. HASIL MODEL BASELINE (RANDOM FOREST DEFAULT) ===")
print(f"5-Fold CV Accuracy : {base_cv_mean:.4f}")
print(f"Test Accuracy      : {base_acc:.4f}")
print(f"Test Precision     : {base_prec:.4f}")
print(f"Test Recall        : {base_rec:.4f}")
print(f"Test F1-Score      : {base_f1:.4f}")

# 4. Hyperparameter Tuning dengan Optuna (35 Trial)
def objective(trial):
    n_estimators      = trial.suggest_int("n_estimators", 50, 300)
    max_depth         = trial.suggest_int("max_depth", 5, 30)
    min_samples_split = trial.suggest_int("min_samples_split", 2, 15)
    min_samples_leaf  = trial.suggest_int("min_samples_leaf", 1, 8)
    max_features      = trial.suggest_categorical("max_features", ["sqrt", "log2"])

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    scores = cross_val_score(model, X_train_cv, y_train_cv, cv=cv, scoring="accuracy", n_jobs=-1)
    return scores.mean()

print("\nMemulai Hyperparameter Tuning dengan Optuna (35 Trial)...")
sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
study = optuna.create_study(direction="maximize", sampler=sampler)
study.optimize(objective, n_trials=35)

print("\n=== 2. HASIL OPTIMASI OPTUNA ===")
print("Jumlah trial dijalankan       :", len(study.trials))
print("Best Value (CV Accuracy)      :", f"{study.best_value:.4f}")
print("Best Parameters (best_params) :", study.best_params)

# 5. Evaluasi Model Final pada Test Set
best_rf = RandomForestClassifier(**study.best_params, random_state=RANDOM_STATE, n_jobs=-1)
best_rf.fit(X_train_cv, y_train_cv)
y_pred_opt = best_rf.predict(X_test)

opt_acc  = accuracy_score(y_test, y_pred_opt)
opt_prec = precision_score(y_test, y_pred_opt, average="weighted")
opt_rec  = recall_score(y_test, y_pred_opt, average="weighted")
opt_f1   = f1_score(y_test, y_pred_opt, average="weighted")

print("\n=== 3. PERBANDINGAN FINAL PADA TEST SET (676 CITRA) ===")
print(f"Baseline -> CV: {base_cv_mean:.4f} | Test Acc: {base_acc:.4f} | Prec: {base_prec:.4f} | Rec: {base_rec:.4f} | F1: {base_f1:.4f}")
print(f"Optuna   -> CV: {study.best_value:.4f} | Test Acc: {opt_acc:.4f} | Prec: {opt_prec:.4f} | Rec: {opt_rec:.4f} | F1: {opt_f1:.4f}")
print("\nClassification Report Model Tuned:\n")
print(classification_report(y_test, y_pred_opt, target_names=class_names))

# 6. Simpan Visualisasi Grafik Optuna ke PNG
vis_mpl.plot_optimization_history(study)
plt.title("Optimization History - Deteksi Penyakit Cabai (Optuna)")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "optimization_history_cabai.png"), dpi=300)
plt.close()

vis_mpl.plot_param_importances(study)
plt.title("Parameter Importances - Deteksi Penyakit Cabai (Optuna)")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "param_importances_cabai.png"), dpi=300)
plt.close()

print("\nSelesai! Grafik berhasil disimpan sebagai 'optimization_history_cabai.png' dan 'param_importances_cabai.png'.")