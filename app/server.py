import io, time
import numpy as np
import onnxruntime as ort
from PIL import Image
from fastapi import FastAPI, WebSocket


app = FastAPI()
session = ort.InferenceSession("garbage_int8.onnx", providers=["CPUExecutionProvider"])
classes = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess(imageBytes):
    img = Image.open(io.BytesIO(imageBytes)).convert("RGB").resize((224, 224))
    arr = (np.array(img, dtype=np.float32) / 255.0 - mean) / std
    return np.transpose(arr, (2, 0, 1))[None, ...]

from fastapi.responses import FileResponse

@app.get("/")
async def index():
    return FileResponse("index.html")

confidenceThreshold = 0.30
@app.websocket("/ws")
async def streamPredict(ws: WebSocket):
    await ws.accept()
    while True:
        frameBytes = await ws.receive_bytes()
        start = time.perf_counter()
        logits = session.run(["output"], {"input": preprocess(frameBytes)})[0][0]
        latencyMs = (time.perf_counter() - start) * 1000
        probs = np.exp(logits) / np.sum(np.exp(logits))
        idx = int(np.argmax(probs))
        topProb = float(probs[idx])

        isKnown = topProb >= confidenceThreshold
        await ws.send_json({
            "label": classes[idx] if isKnown else "Object unknown",
            "confidence": round(topProb * 100, 1),
            "latency_ms": round(latencyMs, 1),
            "known": isKnown
        })