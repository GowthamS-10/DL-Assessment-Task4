"""FastAPI sentiment endpoint; model and tokenizer are loaded once at startup."""
import os
from pathlib import Path

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path(os.getenv("MODEL_DIR", "artifacts/distilbert-imdb"))
if not MODEL_DIR.exists():
    raise RuntimeError(f"Fine-tuned model not found at {MODEL_DIR}. Run SaveTask4.py first.")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
app = FastAPI(title="IMDb sentiment prediction")


class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, description="Text to classify")


@app.post("/predict")
def predict(request: PredictionRequest):
    # Whitespace-only input is empty for this task, so return the same 422 as empty text.
    if not request.text.strip():
        from fastapi import HTTPException
        raise HTTPException(status_code=422, detail="text must not be empty")
    inputs = tokenizer(request.text, return_tensors="pt", truncation=True, max_length=256)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        probabilities = torch.softmax(model(**inputs).logits, dim=-1)[0]
    index = int(probabilities.argmax().item())
    return {"label": model.config.id2label[index], "confidence": round(float(probabilities[index]), 6)}
