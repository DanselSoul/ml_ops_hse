import os
import pickle
import boto3
import numpy as np
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

s3 = boto3.client(
    "s3",
    endpoint_url="https://storage.yandexcloud.net",
    aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
    aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
    region_name="ru-central1"
)

response = s3.get_object(
    Bucket="mlops26-course-bucket",
    Key="prepared/listings.csv"
)

with response["Body"] as body:
    df = pd.read_csv(body, dtype={"listing_id": str})

df = df.drop_duplicates().reset_index(drop=True)
df = df[df["price"].notna() & (df["price"] > 0)].copy()

numeric_features = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights"
]

categorical_features = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type"
]

target = "price"

X = df[numeric_features + categorical_features]
y = df[target]

split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    split.split(X, y, groups=df["listing_id"])
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

numeric_pipe = Pipeline([
    ("fill", SimpleImputer(strategy="median")) # пропуски через медиану
])

category_pipe = Pipeline([
    ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
    ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)) # применяю OHE
])

prepare = ColumnTransformer([
    ("numbers", numeric_pipe, numeric_features),
    ("category", category_pipe, categorical_features)
])

model = HistGradientBoostingRegressor(
    min_samples_leaf=50,
    max_iter=300,
    max_depth=10,
    learning_rate=0.1,
    loss="absolute_error",
    early_stopping=False,
    random_state=42
)

pipeline = Pipeline([
    ("prepare", prepare),
    ("model", model)
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

print(f"MAE: {mean_absolute_error(y_test, y_pred):.4f}")
print(f"RMSE: {mean_squared_error(y_test, y_pred) ** 0.5:.4f}")
print(f"R2: {r2_score(y_test, y_pred):.4f}")

#сохраняю пайплайн
MODEL_PATH = Path("models/model.pkl")
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(MODEL_PATH, "wb") as file:
    pickle.dump(pipeline, file)

print("Model saved:", MODEL_PATH)
print("Training completed")