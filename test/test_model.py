import pickle
import numpy as np
import pandas as pd

from fastapi.testclient import TestClient

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingRegressor

from src import api


# создание тестового Pipeline

def create_pipeline():
    X = pd.DataFrame({
        "latitude": [51.5, 51.6, None, 51.4],
        "room_type": [
            "Entire home/apt",
            "Private room",
            "Entire home/apt",
            None
        ]
    })

    y = [100, 80, 120, 90]

    numeric_pipe = Pipeline([
        ("fill", SimpleImputer(strategy="median"))
    ])

    category_pipe = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    prepare = ColumnTransformer([
        ("numbers", numeric_pipe, ["latitude"]),
        ("category", category_pipe, ["room_type"])
    ])

    model = HistGradientBoostingRegressor(
        max_iter=10,
        min_samples_leaf=2,
        early_stopping=False,
        random_state=42
    )

    pipeline = Pipeline([
        ("prepare", prepare),
        ("model", model)
    ])

    pipeline.fit(X, y)

    return pipeline, X


# Тест 1
# пайп обрабатывает пропуски и делает предсказания

def test_pipeline_predict():
    pipeline, X = create_pipeline()

    predictions = pipeline.predict(X)

    assert len(predictions) == len(X)
    assert np.isfinite(predictions).all()


# Тест 2 
# cохранение и загрузка пайплайна

def test_model_save_load(tmp_path):
    pipeline, X = create_pipeline()

    predictions_before = pipeline.predict(X)

    model_path = tmp_path / "model.pkl"

    with open(model_path, "wb") as file:
        pickle.dump(pipeline, file)

    with open(model_path, "rb") as file:
        loaded_pipeline = pickle.load(file)

    predictions_after = loaded_pipeline.predict(X)

    assert np.allclose(predictions_before, predictions_after)


# Тест 3
# работоспособность API

class FakePipeline:
    def predict(self, X):
        return np.array([123.45])


def test_api_predict(monkeypatch):
    monkeypatch.setattr(api, "pipeline", FakePipeline())

    with TestClient(api.app) as client:
        response = client.post(
            "/predict",
            json={
                "latitude": 51.5,
                "room_type": "Entire home/apt"
            }
        )

    assert response.status_code == 200
    assert response.json()["prediction"] == 123.45
