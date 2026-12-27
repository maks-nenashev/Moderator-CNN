import io
import warnings
from pathlib import Path
import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from insightface.app import FaceAnalysis
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

# Подавление предупреждений xFormers / DINOv2 / MobileSAM
warnings.filterwarnings("ignore", category=UserWarning, module="dinov2")
warnings.filterwarnings("ignore", category=UserWarning, message=".*xFormers.*")
warnings.filterwarnings("ignore", category=UserWarning, module=".*mobile_sam.*")
warnings.filterwarnings("ignore", category=UserWarning, message=".*Overwriting.*in registry.*")

from app.core.startup import (
    StartupDashboard,
    configure_virs_logging,
    insightface_diagnostics,
)

app = FastAPI(
    title="FindWay Master AI Engine",
    version="2.0.0",
)

startup = StartupDashboard()
startup.header(app.version)

configure_virs_logging()

# --- Настройки путей ---
BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "weights"
MODELS_DIR = BASE_DIR / "models"

# Целевой и legacy-пути весов модератора
MODERATOR_WEIGHTS = MODELS_DIR / "content_safety" / "moderator_v1.pth"
LEGACY_MODERATOR_WEIGHTS = MODELS_DIR / "dog" / "moderator_v1.pth"

DOG_YOLO_WEIGHTS = MODELS_DIR / "dog" / "dog_yolo_dual.pt"
CAT_YOLO_WEIGHTS = MODELS_DIR / "cat" / "cat_yolo.pt"
HORSE_YOLO_WEIGHTS = MODELS_DIR / "horse" / "yolov8_horse_head.pt"

# --- Блок 1: Модерация Контента ---
CLASSES = ["explicit", "safe"]
model = models.efficientnet_b0()
num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_ftrs, len(CLASSES))

# Разрешение пути к весам модератора
if MODERATOR_WEIGHTS.exists():
    active_weights = MODERATOR_WEIGHTS
elif LEGACY_MODERATOR_WEIGHTS.exists():
    active_weights = LEGACY_MODERATOR_WEIGHTS
    print(f"⚠️ Legacy Warning: Использование устаревшего пути весов {LEGACY_MODERATOR_WEIGHTS}")
else:
    raise RuntimeError(
        f"Критическая ошибка: Веса модератора не найдены ни в {MODERATOR_WEIGHTS}, ни в {LEGACY_MODERATOR_WEIGHTS}"
    )

model.load_state_dict(torch.load(active_weights, map_location="cpu"))
model.eval()
startup.engine(
    "01 Content Safety",
    "EfficientNet-B0",
)

# --- Блок 2: Человеческая биометрия ---
try:
    with insightface_diagnostics():

        face_app = FaceAnalysis(
            name="buffalo_s",
            root=str(WEIGHTS_DIR),
            providers=["CPUExecutionProvider"],
        )

        face_app.prepare(
            ctx_id=-1,
            det_size=(640, 640),
        )

    startup.engine(
        "02 Face Biometrics",
        "InsightFace Buffalo-S",
    )
except Exception as e:
    startup.failure(
        "02 Face Biometrics",
        "InsightFace Buffalo-S",
        e,
    )

# --- Блок 3: Собачья биометрия ---
dog_service = None
try:
    from app.services.dog_biometrics_service import DogBiometricsService
    dog_service = DogBiometricsService(yolo_weights_path=str(DOG_YOLO_WEIGHTS))
    startup.engine(
        "03 Dog Biometrics",
        "DINOv2 ViT-S/14 | 384D",
    )
except Exception as e:
    startup.failure(
        "03 Dog Biometrics",
        "DINOv2 ViT-S/14 | 384D",
        e,
    )

# --- Блок 4: Кошачья биометрия ---
cat_service = None
try:
    from app.services.cat_biometrics_service import CatBiometricsService
    cat_service = CatBiometricsService(yolo_weights_path=str(CAT_YOLO_WEIGHTS))
    startup.engine(
        "04 Cat Biometrics",
        "DINOv2 ViT-S/14 | 384D",
    )
except Exception as e:
    startup.failure(
        "04 Cat Biometrics",
        "DINOv2 ViT-S/14 | 384D",
        e,
    )

# --- Блок 5: Лошадиная биометрия ---
horse_service = None
try:
    from app.services.horse_cascade_service import HorseCascadeService
    horse_service = HorseCascadeService(detector_path=str(HORSE_YOLO_WEIGHTS), top_k=3, match_threshold=14)
    startup.engine(
        "05 Horse Biometrics",
        "DINOv2 + LoFTR",
    )
except Exception as e:
    startup.failure(
        "05 Horse Biometrics",
        "DINOv2 + LoFTR",
        e,
    )

# Подключение единого роутера биометрии
from app.api.v1.endpoints.biometrics import router as biometrics_router
app.include_router(biometrics_router, prefix="/api/v1", tags=["Biometrics"])

# ============================================================
# FINDWAY VIRS — Visual Instance Retrieval System v1.0
# ============================================================
#
# Independent model registry and runtime lifecycle.
# Model loading is deferred until the first inference request.
# Request protection applies exclusively to VIRS endpoints.
# Existing CNN and biometrics services remain unchanged.

from app.items.router import router as virs_router
from app.items.middleware import VIRSBodyLimitMiddleware

app.include_router(
    virs_router,
    prefix="/api/v1",
)

app.add_middleware(
    VIRSBodyLimitMiddleware,
)


# ============================================================
# FINDWAY EQUINE M01 — VERSIONED RETRIEVAL
# ============================================================

from app.api.v1.endpoints.equine_retrieval import (
    router as equine_retrieval_router,
    is_enabled as equine_m01_enabled,
    MAX_IMAGE_BYTES as EQUINE_MAX_IMAGE_BYTES,
)

from app.items.middleware import MULTIPART_OVERHEAD_BYTES

if equine_m01_enabled():

    app.include_router(
        equine_retrieval_router,
        prefix="/api/v1",
        tags=["Equine Retrieval"],
    )

    app.add_middleware(
        VIRSBodyLimitMiddleware,
        request_limits={
            "/api/v1/horse/retrieval/m01": (
                EQUINE_MAX_IMAGE_BYTES
                + MULTIPART_OVERHEAD_BYTES
            ),
        },
        capacity_detail="equine_capacity_exceeded",
    )

# Register VIRS without loading inference models.
from app.items.config import OTHER_CONFIG

startup.engine(
    "06 Visual Retrieval",
    "YOLOv8n + DINOv2 + SIFT",
    status="STANDBY",
)

startup.engine(
    "07 General Visual",
    "DINOv2 ViT-B/14 reg4 | 768D",
    status="STANDBY" if OTHER_CONFIG is not None else "DISABLED",
)

startup.virs_configuration()



preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

@app.post("/moderate")
async def moderate_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        input_tensor = preprocess(image).unsqueeze(0)

        with torch.no_grad():
            features = model.features(input_tensor)
            pooled_features = model.avgpool(features)
            flattened = torch.flatten(pooled_features, 1)
            
            # Извлечение первых 512 измерений эмбеддинга
            embedding = flattened.cpu().numpy().tolist()[0][:512]
            
            outputs = model.classifier(flattened)
            probs = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence, class_idx = torch.max(probs, 0)

        verdict = CLASSES[class_idx.item()]
        conf_value = float(confidence.item())
        
        status = "allowed"
        if verdict != "safe":
            status = "blocked" if conf_value > 0.90 else "manual_review"

        return {
            "verdict": verdict,
            "status": status,
            "confidence": round(conf_value * 100, 2),
            "embedding": embedding,
            "filename": file.filename,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/recognize")
async def recognize_faces(file: UploadFile = File(...)):
    try:
        image_data = await file.read()
        nparr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Invalid image format")

        faces = face_app.get(img)
        results = [{
            "bbox": face.bbox.astype(int).tolist(),
            "conf": round(float(face.det_score), 4),
            "embedding": face.embedding.astype(float).tolist(),
        } for face in faces]

        return {"faces_found": len(results), "data": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# All engine registrations and API declarations completed.
startup.complete()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001, workers=1)