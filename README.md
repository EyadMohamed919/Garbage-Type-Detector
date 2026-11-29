# EcoSort Vision
### Real-Time Edge Waste & Recycling Classifier

An end-to-end computer vision system built with **PyTorch**, **ONNX Runtime**, **FastAPI**, and **WebSockets** to classify waste items in real time from desktop webcams or mobile device cameras. Powered by a quantized `EfficientNet-B0` model (`94.48%` test accuracy across 6 categories), the application streams live camera frames, filters out unrecognized background objects via confidence thresholding (`Object unknown`), and displays real-time predictions with sub-40ms CPU inference latency.

---

## Key Features

- **High-Accuracy Transfer Learning (`94.48%`):** Two-stage fine-tuned `EfficientNet-B0` classifier trained across `13,901` waste images (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`).
- **Edge-Ready INT8 Quantization:** Exported from PyTorch to ONNX and dynamically quantized to `QUInt8`, shrinking the model footprint to **< 6 MB** and enabling fast CPU inference without requiring PyTorch at runtime.
- **Real-Time WebSocket Streaming:** Asynchronous FastAPI backend (`/ws`) receives live JPEG frames from the browser and returns class labels, confidence percentages, and per-frame latency (`ms`).
- **Unknown Object Rejection:** Applies a confidence threshold (`65%`) to classify empty backgrounds or out-of-distribution items as **`Object unknown`** rather than forcing false positives.
- **Desktop & Mobile Camera Support:** Single-file responsive HUD interface supporting rear-camera selection (`facingMode: "environment"`) and local HTTPS (`cert.pem` / `key.pem`) for mobile browser camera access.

---

## Project Structure

```text
GarbageTypeDetector/
├── app/
│   ├── server.py                      # FastAPI + WebSocket ONNX inference server
│   ├── index.html                     # Live camera stream & HUD frontend
│   ├── cert.pem                       # Local SSL certificate for mobile HTTPS access
│   └── key.pem                        # Local SSL private key
├── models/
│   ├── best_efficientnet_garbage.pth  # Best PyTorch checkpoint (94.58% val / 94.48% test)
│   ├── garbage.onnx                   # FP32 exported ONNX model
│   ├── garbage_int8.onnx              # INT8 dynamically quantized ONNX model
│   ├── export.py                      # PyTorch-to-ONNX export & quantization script
│   └── dataset/
│       └── images/
│           ├── cardboard/
│           ├── glass/
│           ├── metal/
│           ├── paper/
│           ├── plastic/
│           └── trash/
├── train.ipynb                        # Model training, fine-tuning & evaluation notebook
└── README.md
```

---

## Quick Start (Real-Time Web App)

### 1. Install Dependencies
```bash
pip install fastapi uvicorn onnxruntime pillow numpy torch torchvision
```

### 2. Export & Quantize the Model (Optional if `.onnx` already exists)
Convert the trained PyTorch checkpoint into an INT8 quantized ONNX graph:
```bash
python models/export.py
```

### 3. Run the FastAPI Server
Start the server on port `8080`:
```bash
uvicorn app.server:app --host 0.0.0.0 --port 8080 --reload
```
Open **`http://127.0.0.1:8080`** in your browser to start classifying items via your webcam.

### 4. Mobile Camera Access (HTTPS)
Mobile browsers require a secure context (`HTTPS`) to grant rear-camera access over a local network. Generate a self-signed certificate inside `app/` and launch Uvicorn with SSL:
```bash
openssl req -x509 -newkey rsa:2048 -keyout app/key.pem -out app/cert.pem -days 365 -nodes -subj "/CN=localhost"
uvicorn app.server:app --host 0.0.0.0 --port 8080 --ssl-keyfile app/key.pem --ssl-certfile app/cert.pem
```
Navigate to **`https://<YOUR_LOCAL_IP>:8080`** on your phone, accept the self-signed certificate prompt, and allow camera permissions.

---

## Model Training & Methodology

### Dataset Overview
- **Total Images:** 13,901 images
- **Classes (6):** `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`
- **Reproducible Split (`seed=42`, 70% / 15% / 15%):**
  - **Training Set:** 9,731 images
  - **Validation Set:** 2,085 images
  - **Test Set:** 2,085 images

### Data Preprocessing & Augmentation
- **Training Pipeline:** `RandomResizedCrop(224)` and `RandomHorizontalFlip()` for spatial invariance, followed by tensor conversion and ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Validation & Inference Pipeline:** Standardized `224x224` resizing and ImageNet normalization matching `EfficientNet_B0_Weights.DEFAULT`.

### Two-Stage Transfer Learning Strategy
Trained for **15 epochs** (`batch_size=32`) using `CrossEntropyLoss` with **label smoothing (`0.1`)** to improve calibration and support confidence-based unknown rejection:
1. **Phase 1 — Feature Extraction (Epochs 1–3):** Froze all convolutional backbone layers (`model.features`) and trained only the custom 6-class linear head (`model.classifier[1]`) using `AdamW` (`lr=1e-3`, `weight_decay=1e-4`) and `CosineAnnealingLR`.
2. **Phase 2 — Full Fine-Tuning (Epochs 4–15):** Unfroze the entire `EfficientNet-B0` backbone at Epoch 4 with a reduced learning rate (`lr=2e-4`) and a fresh `CosineAnnealingLR` schedule (`T_max=12`), boosting validation accuracy from `79.76%` to a peak of **`94.58%`** at Epoch 12.

---

## Test Set Performance

Evaluated on the held-out test set (`2,085` unseen images):

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Cardboard** | 0.95 | 0.97 | 0.96 | 299 |
| **Glass** | 0.96 | 0.96 | 0.96 | 366 |
| **Metal** | 0.91 | 0.96 | 0.94 | 338 |
| **Paper** | 0.97 | 0.93 | 0.95 | 358 |
| **Plastic** | 0.95 | 0.90 | 0.93 | 346 |
| **Trash** | 0.95 | 0.97 | 0.96 | 378 |
| **Overall / Macro Avg** | **0.95** | **0.95** | **0.95** | **2,085** |

---

## Standalone ONNX Inference Example

```python
import numpy as np
import onnxruntime as ort
from PIL import Image

classes = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
session = ort.InferenceSession("models/garbage_int8.onnx", providers=["CPUExecutionProvider"])

img = Image.open("sample_image.jpg").convert("RGB").resize((224, 224))
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
tensor = np.transpose((np.array(img, dtype=np.float32) / 255.0 - mean) / std, (2, 0, 1))[None, ...]

logits = session.run(["output"], {"input": tensor})[0][0]
probs = np.exp(logits) / np.sum(np.exp(logits))
idx = int(np.argmax(probs))
confidence = float(probs[idx])

label = classes[idx] if confidence >= 0.65 else "Object unknown"
print(f"Predicted: {label} ({confidence * 100:.2f}%)")
```