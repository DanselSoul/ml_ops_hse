# ml_ops_hse
Репозиторий для проекта по ML/DL Ops ВШЭ, S3, sklearn, Docker

## Задача
Решаю задачу прогнозирования стоимости аренды жилья Airbnb в Лондоне на основании характеристик недвижимости и её местоположения

## Данные

Inside Airbnb.
Целевая переменная: price

## Настройка окружения

Для установки зависимостей:

    pip install -r requirements.txt

Для подключения к S3 необходимо создать файл .env
в корне проекта со следующими переменными:

- AWS_ACCESS_KEY_ID
- AWS_SECRET_ACCESS_KEY

## Структура проекта

- src/ - исходный код и ноутбуки.
- data/ - локальная копия датасета.
- models/ - артефакты обученных моделей.
- requirements.txt - зависимости проекта.

## Обучение модели

Итоговая модель: HistGradientBoostingRegressor.

Метрики качества:

| Метрика | Значение |
|---|---:|
| MAE | 90.1640 |
| RMSE | 348.1705 |
| R2 | 0.2300 |

## Sklearn Pipeline

Предобработка и модель объединены в sklearn Pipeline:

- SimpleImputer - заполнение пропущенных значений.
- OneHotEncoder - кодирование категориальных признаков.
- ColumnTransformer - объединение преобразований.
- HistGradientBoostingRegressor - прогнозирование стоимости аренды.

Модель созранена в models/model.pkl.

## Docker Batch

Обучение модели выполняется автоматически в Docker-контейнере train.

## Docker API

FastAPI загружает обученный sklearn Pipeline из общего
Docker volume и предоставляет POST /predict для
прогнозирования стоимости аренды.

### Запуск проекта

```bash
docker compose up --build
```

### Проверка API

Swagger: http://localhost:8000/docs

Пример тела запроса POST /predict:
```json
{
    "latitude": 51.5111,
    "longitude": -0.19825,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 4,
    "neighbourhood_cleansed": "Kensington and Chelsea",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
}
```

API возвращает прогноз стоимости аренды в JSON.

## MLflow

Для отслеживания экспериментов используется MLflow.

Проведены два эксперимента:
- 100 итераций;
- 300 итераций.

Результаты экспериментов хранятся локально в mlflow.db

## Тестирование

Реализованы три теста:
- test_pipeline_predict - проверка работы pipeline
- test_model_save_load - проверка сохранения и загрузки модели
- test_api_predict - проверка API

Запуск тестов:
```python -m pytest -v```
Все три теста успешно пройдены.

## Continuous Integration

При каждом push и pr автоматически выполняются:
- Подготовка окружения
- Установка зависимостей
- Запуск автоматических тестов

Результаты выполнения тестов в actions github

## Streamlit

Для анализа результатов инференса используется Streamlit.

Приложение позволяет:
- Загружать CSV с базовой и новой выборками предсказаний
- Просматривать количество объектов
- Рассчитывать основные статистики
- Сравнивать выборки с помощью boxplot