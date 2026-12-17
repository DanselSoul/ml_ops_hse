# Вспомогатлеьный файл для генерации csv сегенрирован Chat GPT на основе файлов прошлых этапов

import os
import pickle
import boto3
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv

root = Path(__file__).resolve().parent.parent
load_dotenv(root / ".env")

s3 = boto3.client(
    "s3",
    endpoint_url="https://storage.yandexcloud.net",
    aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
    aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
    region_name="ru-central1"
)

df = pd.read_csv(
    s3.get_object(
        Bucket="mlops26-course-bucket",
        Key="prepared/listings.csv"
    )["Body"]
)

features = [
    "latitude", "longitude", "accommodates",
    "bathrooms", "bedrooms", "beds", "minimum_nights",
    "neighbourhood_cleansed", "property_type", "room_type"
]

df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
date = df["snapshot_date"].max()

with open(root / "models/model.pkl", "rb") as f:
    model = pickle.load(f)

baseline = df[df["snapshot_date"] < date]
new = df[df["snapshot_date"] == date]

(root / "data").mkdir(exist_ok=True)

for name, data in [("baseline", baseline), ("new", new)]:
    predictions = model.predict(data[features])

    pd.DataFrame({"prediction": predictions}).to_csv(
        root / f"data/{name}_predictions.csv",
        index=False
    )

print("CSV files created!")