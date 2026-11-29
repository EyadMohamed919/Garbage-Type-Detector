# EcoSort Vision
## Real-Time Edge Waste & Recycling Classifier
--------------------------------------------------------------------------------
# Garbage Type Classifier Model

An image classification deep learning model built with PyTorch and transfer learning (`EfficientNet-B0`) to classify waste items into 6 distinct categories: **cardboard**, **glass**, **metal**, **paper**, **plastic**, and **trash**. The model achieves **94.48% accuracy** on the held-out test set.

---

## Dataset Overview

- **Total Images:** 13,901 images
- **Classes (6):** `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`
- **Data Split (70% / 15% / 15%):**
  - **Training Set:** 9,731 images
  - **Validation Set:** 2,085 images
  - **Test Set:** 2,085 images

---

## Step-by-Step Methodology

### 1. Environment & Hardware Setup
- Configured the PyTorch pipeline to automatically utilize CUDA GPU acceleration (`cuda`) when available, falling back to `cpu` otherwise.
- Used `pandas` and `PIL` for metadata inspection and image handling, alongside `torchvision` and `scikit-learn` for transformations, modeling, and evaluation.

### 2. Data Preprocessing & Augmentation
- **Training Transformations:** Applied `RandomResizedCrop(224)` and `RandomHorizontalFlip()` to prevent overfitting and improve spatial invariance, followed by tensor conversion and ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Validation/Inference Transformations:** Used the default preprocessing pipeline bundled with `EfficientNet_B0_Weights.DEFAULT`.

### 3. Custom Dataset & DataLoaders
- Implemented a custom `GarbageStoreDataset` class inheriting from `torch.utils.data.Dataset` to parse image file paths and labels from text annotations, dynamically map class names to integer indices, and load RGB images on the fly.
- Partitioned the dataset reproducibly (`manual_seed(42)`) into training, validation, and test subsets, wrapped in `DataLoader` instances with a batch size of `32` and `num_workers=4`.

### 4. Model Architecture (Transfer Learning)
- Loaded a pretrained **EfficientNet-B0** backbone (`EfficientNet_B0_Weights.DEFAULT`).
- Replaced the final linear classification head (`model.classifier[1]`) to output predictions across the **6 garbage classes**.

### 5. Two-Stage Training Strategy
Trained the model for **15 epochs** using `CrossEntropyLoss` with **label smoothing (`0.1`)** to improve generalization and confidence calibration:
- **Phase 1 — Feature Extraction (Epochs 1–3):** Froze all convolutional backbone layers (`model.features`) and trained only the newly initialized classifier head using `AdamW` (`lr=1e-3`, `weight_decay=1e-4`) and a `CosineAnnealingLR` scheduler.
- **Phase 2 — Fine-Tuning (Epochs 4–15):** Unfroze the entire `EfficientNet-B0` backbone at Epoch 4 and lowered the learning rate (`lr=2e-4`) with a fresh `CosineAnnealingLR` schedule (`T_max=12`) to adapt deeper feature representations to the waste dataset.
- **Checkpointing:** Automatically saved model weights (`best_efficientnet_garbage.pth`) whenever validation accuracy reached a new peak.

### 6. Training Progression & Evaluation
- Training loss steadily decreased from **1.1496** (Epoch 1) to **0.5281** (Epoch 15).
- Validation accuracy jumped significantly after unfreezing the backbone at Epoch 4 (from `79.76%` to `88.39%`), peaking at **94.58%** in Epoch 12.
- Evaluated the best checkpoint on the unseen test set (`2,085` images), achieving **94.48% overall test accuracy** with balanced precision, recall, and F1-scores across all six categories.

---

## Test Set Performance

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

## Inference Example

To run predictions on a single image using the saved weights (`best_efficientnet_garbage.pth`):

```python
import torch
from PIL import Image
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
classes = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

weights = EfficientNet_B0_Weights.DEFAULT
preprocess = weights.transforms()

model = efficientnet_b0(weights=None)
model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(classes))
model.load_state_dict(torch.load("best_efficientnet_garbage.pth", map_location=device))
model.to(device).eval()

img = Image.open("sample_image.jpg").convert("RGB")
input_tensor = preprocess(img).unsqueeze(0).to(device)

with torch.no_grad():
    probs = torch.softmax(model(input_tensor), dim=1)
    confidence, pred_idx = torch.max(probs, dim=1)

print(f"Predicted: {classes[pred_idx.item()]} ({confidence.item() * 100:.2f}%)")
