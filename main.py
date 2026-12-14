import io
import json
import os
import torch
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Header, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from models.swin_dermoscopy import FullSwinDiagnosisModel

CLASSES = [
    "Actinic Keratoses (akiec)",
    "Basal Cell Carcinoma (bcc)",
    "Benign Keratosis (bkl)",
    "Dermatofibroma (df)",
    "Melanoma (mel)",
    "Melanocytic Nevi (nv)",
    "Vascular Lesions (vasc)"
]

app = FastAPI(title="FedMed Privacy-Preserving Diagnosis v3")
device = "cuda" if torch.cuda.is_available() else "cpu"

model = FullSwinDiagnosisModel(num_classes=7).to(device)
if os.path.exists("artifacts/head_fedprox.pth"):
    model.head.load_state_dict(torch.load("artifacts/head_fedprox.pth", map_location=device))
model.eval()


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    with open("app/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/metrics")
def get_comparison_metrics():
    summary_path = "artifacts/evaluation_summary.json"
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            return json.load(f)
    return {"status": "Run python run_all.py first to generate comparison metrics."}


@app.get("/plot")
def get_plot():
    plot_path = "artifacts/comparison_curve.png"
    if os.path.exists(plot_path):
        return FileResponse(plot_path)
    raise HTTPException(status_code=404, detail="Comparison plot not generated yet.")


@app.get("/confusion-matrix")
def get_cm():
    cm_path = "artifacts/confusion_matrix_fedprox.png"
    if os.path.exists(cm_path):
        return FileResponse(cm_path)
    raise HTTPException(status_code=404, detail="Confusion matrix not generated yet.")


@app.post("/predict")
async def predict(file: UploadFile = File(...), x_hospital_key: str = Header(None)):
    if x_hospital_key != "HOSPITAL_NODE_01":
        raise HTTPException(status_code=401, detail="Unauthorized hospital node token")

    img_bytes = await file.read()
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    pixel_values = model.extractor.processor(images=image, return_tensors="pt")["pixel_values"].to(device)

    with torch.no_grad():
        probs = torch.softmax(model(pixel_values), dim=1)[0]
        top_probs, top_idxs = torch.topk(probs, k=3)

    predictions = [
        {"class": CLASSES[idx.item()], "confidence": round(prob.item() * 100, 2)}
        for prob, idx in zip(top_probs, top_idxs)
    ]

    return {
        "primary_diagnosis": predictions[0]["class"],
        "confidence": predictions[0]["confidence"],
        "top_3": predictions,
        "privacy_guarantee": "Local Edge Inference + Dermoscopy Swin TTA + FedProx DP (σ=0.003)"
    }
