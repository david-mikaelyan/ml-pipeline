import os
import pickle
import pandas as pd
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

app = FastAPI(title="Airbnb Price Predictor")

# Загрузка
MODEL_PATH = 'models/model.pkl'
model = None

@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        print("Модель загружена")
    else:
        print(f"Модель не найдена {MODEL_PATH}")

class PredictionRequest(BaseModel):
    accommodates: float
    bathrooms: float
    bedrooms: float
    beds: float
    minimum_nights: float
    neighbourhood_cleansed: str
    property_type: str
    room_type: str

@app.post("/predict")
def predict(request: PredictionRequest):
    if model is None:
        return {"error": "Модель не загружена"}
    
    # Преобразуем в DataFrame
    data = pd.DataFrame([request.dict()])
    
    # предсказание в логарифме
    pred_log = model.predict(data)[0]
    # Возвращаем в реальных единицах
    pred_real = np.expm1(pred_log)
    
    return {"predicted_price": round(float(pred_real), 2)}