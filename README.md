# ml-pipeline

ДЗ 1. Читаем данные из S3, обучаем sklearn Pipeline, отдаём предсказания через FastAPI в Docker.
ДЗ 2. Добавили MLflow, тесты, CI и Streamlit.
Каждая часть в отдельной ветке и PR    
## Что где лежит
.
├── .github/workflows/tests.yml # CI: pytest на push и PR
├── docker/
│ ├── Dockerfile.api
│ └── Dockerfile.train
├── examples/
│ ├── predictions_baseline.csv
│ └── predictions_new.csv
├── models/ # в git не идёт
├── scripts/generate_predictions.py
├── src/
│ ├── api.py # FastAPI, POST /predict
│ └── train.py # загрузка из S3, обучение
├── tests/
│ ├── test_api.py
│ ├── test_data.py
│ └── test_pipeline.py
├── 01_training.ipynb
├── 02_pipeline.ipynb
├── 03_mlflow.ipynb
├── app.py # Streamlit
├── docker-compose.yml
├── pytest.ini
├── requirements.txt
├── requirements.txt
├── .env.example
└── README.md

## S3

Скопируй `.env.example` в `.env` и заполни:

- `S3_ENDPOINT` — адрес хранилища
- `S3_REGION` — регион (`ru-central1`)
- `S3_ACCESS_KEY`
- `S3_SECRET_KEY`
- `S3_BUCKET`
- `S3_FILE_KEY` — `prepared/train.csv`

`.env` в `.gitignore`, ключи в репозиторий не попадают.

## Docker
pip install -r requirements.txt
docker-compose up --build

text

`train` читает `prepared/train.csv` из S3, чистит данные, обучает HistGradientBoostingRegressor в Pipeline и сохраняет models/model.pkl. далее поднимается FastAPI на http://localhost:8000

## MLflow

03_mlflow.ipynb` нужно открыть в Jupyter, прогнать сверху вниз. Два запуска с разными max_iter / max_depth / learning_rate, логируются параметры, rmse, r2 и модель. В конце таблица через mlflow.search_runs().

## Тесты
pytest -v
- test_data.py prepare_data на маленьком DataFrame
- test_pipeline.py build_pipeline, save/load через pickle
- test_api.py  POST /predict` через TestClient и фейковую модель

## CI

.github/workflows/tests.yml ставит Python 3.13, зависимости из requirements.txt
Результаты во вкладке Actions.

## Streamlit

Нужно сгенерировать CSV если его ещё нет

Запустить приложение:

Открывается на http://localhost:8501. Загружает CSV или  examples, 
показывает число объектов, среднее, медиану, максимум, гистограмму predicted_price и т.д

## Ветки

- feature/initial-setup структура, gitignore, readme
- feature/training код обучения
- feature/docker-batch docker train
- feature/docker-api docker api
- feature/mlflow  MLflow ноутбук
- feature/tests  рефакторинг train.py, тесты
- feature/ci  workflow
- feature/streamlit  app.py, скрипты, примеры
- feature/readme   README
