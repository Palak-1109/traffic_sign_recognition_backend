from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import json
import io

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this when deploying
    allow_methods=["*"],
    allow_headers=["*"],
)

model = load_model("traffic_sign_model.keras")

with open("class_names.json", "r") as f:
    class_names = json.load(f)

@app.get("/")
def home():
    return {"message": "Traffic Sign Recognition API is running"}

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    image = Image.open(io.BytesIO(await file.read()))
    image = image.convert("RGB").resize((32, 32))

    img = np.array(image, dtype=np.float32) / 255.0
    img = np.expand_dims(img, axis=0)

    predictions = model.predict(img)
    class_id = int(np.argmax(predictions[0]))

    return {
        "class_id": class_id,
        "predicted_class": class_names[class_id],
        "confidence": float(np.max(predictions[0]))
    }
