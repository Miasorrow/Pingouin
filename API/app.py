from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from PIL import Image
import io
import torch
from torchvision import transforms, models
import json

# -------------------------
# LIFESPAN : charger le modèle au démarrage
# -------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1️⃣ Charger les classes depuis classes.json
    with open("classes.json", "r") as f:
        app.state.classes = json.load(f)

    num_classes = len(app.state.classes)

    # 2️⃣ Créer le modèle ResNet18 adapté
    model = models.resnet18(weights=None)  # Nouveau format PyTorch
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)

    # 3️⃣ Charger les poids du checkpoint
    checkpoint = torch.load("best_model.pth", map_location="cpu")
    
    # Le checkpoint contient maintenant un dictionnaire avec 'model_state_dict'
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    app.state.model = model

    # 4️⃣ Transforms identiques à l'entraînement
    app.state.transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    print(f"✅ Modèle chargé au démarrage avec {num_classes} classes")
    print(f"📋 Classes disponibles : {app.state.classes}")
    yield
    print("🛑 Arrêt de l'API")

# -------------------------
# Créer l'application FastAPI
# -------------------------
app = FastAPI(title="Penguin Classifier API", lifespan=lifespan)

# -------------------------
# CORS
# -------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# Endpoint test
# -------------------------
@app.get("/")
def root():
    return {
        "status": "API is running",
        "classes": app.state.classes,
        "num_classes": len(app.state.classes)
    }

# -------------------------
# Endpoint de prédiction
# -------------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # 1️⃣ Lire les bytes de l'image
    image_bytes = await file.read()

    # 2️⃣ Convertir en PIL.Image RGB
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return {"error": "Invalid image file"}

    # 3️⃣ Transformer en tensor + batch dimension
    tensor = app.state.transforms(image).unsqueeze(0)

    # 4️⃣ Prédiction
    model = app.state.model
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        conf, pred_idx = torch.max(probs, 1)

    confidence = conf.item()
    class_name = app.state.classes[pred_idx.item()]

    # 5️⃣ Top-3 prédictions
    top3_prob, top3_idx = torch.topk(probs, 3)
    top3 = [
        {
            "class": app.state.classes[i],
            "confidence": round(p.item(), 2)
        }
        for i, p in zip(top3_idx[0], top3_prob[0])
    ]

    # 6️⃣ Déterminer si c'est un manchot ou pas
    # Si la classe prédite est "Not_Penguin" OU si confiance trop faible
    is_penguin = class_name != "Not_Penguin" and confidence >= 0.40
    
    if not is_penguin:
        return {
            "filename": file.filename,
            "prediction": "Not a penguin",
            "is_penguin": False,
            "confidence": round(confidence, 2),
            "top_3": top3,
            "reason": "Classified as Not_Penguin" if class_name == "Not_Penguin" else "Low confidence"
        }

    # 7️⃣ C'est un manchot !
    return {
        "filename": file.filename,
        "prediction": class_name,
        "is_penguin": True,
        "confidence": round(confidence, 2),
        "top_3": top3
    }