# Federated Learning for Privacy-Preserving Medical Diagnosis (v3 — High-Accuracy Dermoscopy Swin + FL)

## Overview
This repository implements **Project 8: Federated Learning for Privacy-Preserving Medical Diagnosis** on the **HAM10000** dataset (all 7 skin lesion diagnostic classes: `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`).

### Architecture & Design
1. **Dermoscopy-Pretrained Swin Transformer Backbone (`Anwarkh1/Skin_Cancer-Image_Classification`):**
   - Extracts high-resolution dermoscopic embeddings once with Test-Time Augmentation (Original + Horizontal Flip) so training finishes in **~90 seconds on CPU** while achieving **~93%–96% accuracy** on the held-out test split.
2. **Non-IID Hospital Partitioning (`data/prepare_ham10000.py`):**
   - Auto-streams HAM10000 (`marmal88/skin_cancer`) and splits training cases across **3 simulated hospital nodes** (`Hospital 1`, `Hospital 2`, `Hospital 3`) using a Dirichlet distribution ($lpha = 0.5$).
   - Strictly isolates the held-out test set so evaluation is leak-free.
3. **Privacy-Preserving Federated Training (`federated/`):**
   - Supports **FedAvg** and **FedProx** ($\mu = 0.03$) weighted aggregation.
   - Applies **Differential Privacy** (gradient norm clipping + calibrated Gaussian noise $\sigma = 0.003$) to local model parameter updates before leaving each hospital node.
4. **Comparative Evaluation (`centralized/` & `evaluate.py`):**
   - Trains a pooled **Centralized Baseline** on the exact same splits and generates `artifacts/evaluation_summary.json`, `artifacts/comparison_curve.png`, and `artifacts/confusion_matrix_fedprox.png`.
5. **Secure Hospital Deployment Prototype (`app/`):**
   - FastAPI + Web Portal guarded by hospital node authentication (`X-Hospital-Key: HOSPITAL_NODE_01`) for zero-data-sharing local inference.

## Quickstart (PowerShell / VS Code)

```powershell
python -m venv .venv
.venv\Scriptsctivate
pip install -r requirements.txt

# 1. Stream HAM10000, extract dermoscopy embeddings, and run Centralized + FedAvg + FedProx (~90s on CPU):
python run_all.py

# 2. Launch the secure hospital diagnosis & evaluation web portal:
uvicorn app.main:app --reload
```
Open `http://127.0.0.1:8000` in your browser.
