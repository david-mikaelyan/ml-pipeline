import os
import boto3
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
import pickle


DROP_COLS = ['price', 'listing_id', 'snapshot_date', 'latitude', 'longitude']


def load_data_from_s3():
    """Читает prepared/train.csv из S3. Требует переменных окружения S3_*."""
    load_dotenv()
    s3 = boto3.client(
        's3',
        endpoint_url=os.getenv('S3_ENDPOINT'),
        aws_access_key_id=os.getenv('S3_ACCESS_KEY'),
        aws_secret_access_key=os.getenv('S3_SECRET_KEY'),
        region_name=os.getenv('S3_REGION', 'ru-central1'),
    )
    bucket = os.getenv('S3_BUCKET')
    key = 'prepared/train.csv'
    print(f"Чтение {key} из {bucket}...")
    obj = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(obj['Body'])


def prepare_data(df, test_size=0.2, random_state=42):
    """Фильтрует цены, убирает служебные колонки, логарифмирует таргет, делает train/test split."""
    df_clean = df[(df['price'] >= 10) & (df['price'] <= 2000)].copy()
    X = df_clean.drop(columns=DROP_COLS)
    y_log = np.log1p(df_clean['price'])

    X_train, X_test, y_train_log, y_test_log = train_test_split(
        X, y_log, test_size=test_size, random_state=random_state
    )

    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()

    return X_train, X_test, y_train_log, y_test_log, numeric_features, categorical_features


def build_pipeline(numeric_features, categorical_features,
                   max_iter=100, max_depth=10, learning_rate=0.1):
    """Собирает sklearn Pipeline: препроцессинг + HistGradientBoostingRegressor."""
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features),
    ])
    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', HistGradientBoostingRegressor(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=42,
        )),
    ])


def evaluate(pipeline, X_test, y_test_log):
    """Возвращает (rmse, r2) в реальных единицах цены."""
    predictions_log = pipeline.predict(X_test)
    predictions_real = np.expm1(predictions_log)
    y_test_real = np.expm1(y_test_log)
    rmse = float(np.sqrt(((predictions_real - y_test_real) ** 2).mean()))
    r2 = float(r2_score(y_test_real, predictions_real))
    return rmse, r2


def save_model(pipeline, path='models/model.pkl'):
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(pipeline, f)
    print(f"Модель сохранена в {path}")


def main():
    df = load_data_from_s3()
    print(df.shape)

    X_train, X_test, y_train_log, y_test_log, numeric_features, categorical_features = prepare_data(df)
    pipeline = build_pipeline(numeric_features, categorical_features)
    pipeline.fit(X_train, y_train_log)

    rmse, r2 = evaluate(pipeline, X_test, y_test_log)
    print(f"RMSE: {rmse:.2f}, R2: {r2:.2f}")

    save_model(pipeline)


if __name__ == "__main__":
    main()