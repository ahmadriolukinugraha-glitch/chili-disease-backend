import os
import io
import uuid
import time
from typing import List
import numpy as np
from PIL import Image
from pydantic import BaseModel, EmailStr
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from ai_edge_litert.interpreter import Interpreter

import models
import auth
from database import get_db

os.makedirs("uploads", exist_ok=True)

app = FastAPI(title="Chilli Leaf Disease Detection API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

# --- MUAT MODEL UTAMA PENYAKIT DAUN CABAI (TFLite) ---
chilli_interpreter = Interpreter(model_path="best_chilli_model.tflite")
chilli_interpreter.allocate_tensors()
chilli_input_details = chilli_interpreter.get_input_details()
chilli_output_details = chilli_interpreter.get_output_details()

CLASS_NAMES = [
    "Chilli __Whitefly",
    "Chilli __Yellowish",
    "Chilli__Anthracnos",
    "Chilli__Damping_Off",
    "Chilli__Leaf_Curl_Virus",
    "Chilli__Leaf_Spot",
    "Chilli__Veinal_Mottle_Virus",
    "Chilli___healthy"
]

# --- MUAT MODEL PENYARING NON-TANAMAN / GATEKEEPER (TFLite) ---
gate_interpreter = Interpreter(model_path="gatekeeper_mobilenetv2.tflite")
gate_interpreter.allocate_tensors()
gate_input_details = gate_interpreter.get_input_details()
gate_output_details = gate_interpreter.get_output_details()

# Indeks kelas ImageNet (0-999) untuk objek yang jelas bukan tanaman
# (manusia/pakaian, hewan peliharaan/liar, kendaraan, elektronik, furnitur, peralatan rumah)
NON_PLANT_RANGES = [
    range(0, 398),    # ikan, burung, amfibi, reptil, serangga, mamalia
    range(400, 900),  # kendaraan, alat musik, elektronik, furnitur, pakaian, peralatan
]

def is_valid_plant_image(pil_image: Image.Image) -> tuple[bool, str]:
    img_gate = pil_image.resize((224, 224))
    # Preprocessing standar MobileNetV2 ImageNet: [-1, 1]
    arr_gate = (np.array(img_gate, dtype=np.float32) / 127.5) - 1.0
    arr_gate = np.expand_dims(arr_gate, axis=0)

    gate_interpreter.set_tensor(gate_input_details[0]["index"], arr_gate)
    gate_interpreter.invoke()
    preds_gate = gate_interpreter.get_tensor(gate_output_details[0]["index"])[0]

    top_indices = np.argsort(preds_gate)[::-1][:3]
    for idx in top_indices:
        prob = float(preds_gate[idx])
        if prob > 0.30 and any(int(idx) in r for r in NON_PLANT_RANGES):
            return False, f"Objek terdeteksi bukan tanaman (skor non-tanaman: {round(prob * 100, 1)}%)."

    return True, "OK"

# Schema Request Body untuk Register & Login
class UserRegister(BaseModel):
    full_name: str
    email: EmailStr
    password: str

class UserLogin(BaseModel):
    email: EmailStr
    password: str

class DeleteHistoriesRequest(BaseModel):
    history_ids: List[int]

# --- HEALTH CHECK ENDPOINT ---
@app.get("/")
def root():
    return {"status": "online", "message": "Chilli Leaf Disease Detection API is running"}

# --- ENDPOINT AUTENTIKASI ---
@app.post("/api/v1/register", status_code=status.HTTP_201_CREATED)
def register(user_data: UserRegister, db: Session = Depends(get_db)):
    existing_user = db.query(models.User).filter(models.User.email == user_data.email).first()
    if existing_user:
        raise HTTPException(status_code=400, detail="Email sudah terdaftar.")
    
    new_user = models.User(
        full_name=user_data.full_name,
        email=user_data.email,
        password_hash=auth.get_password_hash(user_data.password)
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return {"message": "Pendaftaran berhasil, silakan login", "user_id": new_user.id}

@app.post("/api/v1/login")
def login(user_data: UserLogin, db: Session = Depends(get_db)):
    user = db.query(models.User).filter(models.User.email == user_data.email).first()
    if not user or not auth.verify_password(user_data.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Email atau password salah")
    
    access_token = auth.create_access_token(data={"sub": str(user.id)})
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "full_name": user.full_name,
            "email": user.email
        }
    }

# --- ENDPOINT PREDIKSI (Wajib Login + Validasi Tanaman) ---
@app.post("/api/v1/predict")
async def predict(
    file: UploadFile = File(...),
    current_user: models.User = Depends(auth.get_current_user),
    db: Session = Depends(get_db)
):
    start_time = time.time()

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File harus berupa gambar.")

    file_path = None
    try:
        contents = await file.read()
        raw_image = Image.open(io.BytesIO(contents)).convert("RGB")

        # 1. Validasi apakah gambar bukan manusia / hewan / benda mati
        is_plant, reason = is_valid_plant_image(raw_image)
        if not is_plant:
            raise HTTPException(
                status_code=400,
                detail=f"Gambar ditolak: {reason} Harap foto daun tanaman cabai secara jelas."
            )

        # 2. Prediksi menggunakan model penyakit daun cabai (skala 0..1 sesuai training)
        image = raw_image.resize((224, 224))
        img_array = np.expand_dims(np.array(image, dtype=np.float32) / 255.0, axis=0)

        chilli_interpreter.set_tensor(chilli_input_details[0]["index"], img_array)
        chilli_interpreter.invoke()
        predictions = chilli_interpreter.get_tensor(chilli_output_details[0]["index"])[0]

        predicted_idx = int(np.argmax(predictions))
        predicted_class = CLASS_NAMES[predicted_idx]
        confidence = round(float(predictions[predicted_idx]) * 100, 2)

        # 3. Tolak jika tingkat keyakinan model terlalu rendah (< 75%)
        if confidence < 75.0:
            raise HTTPException(
                status_code=400,
                detail=f"Objek tidak dikenali sebagai daun cabai yang valid (tingkat keyakinan hanya {confidence}%). Pastikan foto fokus pada daun cabai."
            )

        # Simpan file fisik ke uploads/ hanya jika sudah lolos validasi
        file_ext = file.filename.split(".")[-1] if "." in file.filename else "jpg"
        unique_filename = f"{uuid.uuid4()}.{file_ext}"
        file_path = f"uploads/{unique_filename}"
        with open(file_path, "wb") as f:
            f.write(contents)

        process_time_ms = round((time.time() - start_time) * 1000, 2)

        disease_info = db.query(models.Disease).filter(
            models.Disease.class_label == predicted_class
        ).first()

        if not disease_info:
            raise HTTPException(status_code=404, detail="Data kelas penyakit belum ada di database.")

        # Simpan riwayat khusus untuk user_id yang sedang login
        new_history = models.DetectionHistory(
            user_id=current_user.id,
            disease_id=disease_info.id,
            image_url=f"/{file_path}",
            confidence_score=confidence,
            inference_time_ms=process_time_ms
        )
        db.add(new_history)
        db.commit()
        db.refresh(new_history)

        return {
            "history_id": new_history.id,
            "class": predicted_class,
            "display_name": disease_info.display_name,
            "confidence": confidence,
            "process_time_ms": process_time_ms,
            "image_url": new_history.image_url,
            "description": disease_info.description,
            "treatment_steps": disease_info.treatment_steps,
            "prevention_tips": disease_info.prevention_tips
        }

    except HTTPException:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
        raise
    except Exception as e:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=f"Kesalahan server: {str(e)}")

# --- ENDPOINT RIWAYAT KHUSUS AKUN LOGIN ---
@app.get("/api/v1/histories")
def get_my_histories(
    current_user: models.User = Depends(auth.get_current_user),
    db: Session = Depends(get_db)
):
    histories = (
        db.query(models.DetectionHistory, models.Disease)
        .join(models.Disease, models.DetectionHistory.disease_id == models.Disease.id)
        .filter(models.DetectionHistory.user_id == current_user.id)
        .order_by(models.DetectionHistory.detected_at.desc())
        .all()
    )
    
    return [
        {
            "id": h.DetectionHistory.id,
            "display_name": h.Disease.display_name,
            "class_label": h.Disease.class_label,
            "confidence": h.DetectionHistory.confidence_score,
            "image_url": h.DetectionHistory.image_url,
            "detected_at": h.DetectionHistory.detected_at,
            "description": h.Disease.description,
            "treatment_steps": h.Disease.treatment_steps,
            "prevention_tips": h.Disease.prevention_tips,
        }
        for h in histories
    ]

# --- ENDPOINT HAPUS RIWAYAT YANG DIPILIH ---
@app.delete("/api/v1/histories")
def delete_selected_histories(
    request: DeleteHistoriesRequest,
    current_user: models.User = Depends(auth.get_current_user),
    db: Session = Depends(get_db)
):
    if not request.history_ids:
        raise HTTPException(status_code=400, detail="Tidak ada riwayat yang dipilih.")

    histories_to_delete = (
        db.query(models.DetectionHistory)
        .filter(
            models.DetectionHistory.user_id == current_user.id,
            models.DetectionHistory.id.in_(request.history_ids)
        )
        .all()
    )

    if not histories_to_delete:
        raise HTTPException(status_code=404, detail="Riwayat tidak ditemukan.")

    for history in histories_to_delete:
        file_path = history.image_url.lstrip("/")
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        db.delete(history)

    db.commit()
    return {"message": f"{len(histories_to_delete)} riwayat berhasil dihapus."}

# --- ENDPOINT HAPUS SEMUA RIWAYAT AKUN ---
@app.delete("/api/v1/histories/all")
def delete_all_histories(
    current_user: models.User = Depends(auth.get_current_user),
    db: Session = Depends(get_db)
):
    histories_to_delete = (
        db.query(models.DetectionHistory)
        .filter(models.DetectionHistory.user_id == current_user.id)
        .all()
    )

    deleted_count = len(histories_to_delete)
    for history in histories_to_delete:
        file_path = history.image_url.lstrip("/")
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        db.delete(history)

    db.commit()
    return {"message": f"Semua riwayat ({deleted_count} item) berhasil dihapus."}