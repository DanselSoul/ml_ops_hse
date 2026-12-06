# минимальная реализация фастапи
# при запуске API загружается готовый Pipeline, post/predict принимает json, отдает предсказание
import pickle
import pandas as pd

from fastapi import FastAPI

app = FastAPI()

with open("models/model.pkl", "rb") as file:
    pipeline = pickle.load(file)


@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    prediction = pipeline.predict(df)

    return {"prediction": float(prediction[0])}