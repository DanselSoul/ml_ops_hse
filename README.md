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

Сборка образа:
docker compose build train

Запуск обучения:
docker compose up --exit-code-from train train

Проверка статуса контейнера:
docker compose ps -a

Проверка сохранённой модели:
docker compose run --rm --no-deps train ls -lh /app/models