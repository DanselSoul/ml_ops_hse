# минимальная реализация фастапи
# при запуске API загружается готовый Pipeline, post/predict принимает json, отдает предсказание

#upd отредактировано для запуска тестов
import pickle
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException

app = FastAPI()

pipeline = None
MODEL_PATH = Path("models/model.pkl")


@app.on_event("startup")
def load_model():
    global pipeline

    if pipeline is None:
        with open(MODEL_PATH, "rb") as file:
            pipeline = pickle.load(file)


@app.post("/predict")
def predict(data: dict):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    df = pd.DataFrame([data])
    prediction = pipeline.predict(df)

    return {"prediction": float(prediction[0])}