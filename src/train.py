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
from sklearn.metrics import mean_squared_error, r2_score
import pickle

def main():
    load_dotenv()

    s3 = boto3.client(
        's3',
        endpoint_url=os.getenv('S3_ENDPOINT'),
        aws_access_key_id=os.getenv('S3_ACCESS_KEY'),
        aws_secret_access_key=os.getenv('S3_SECRET_KEY'),
        region_name='ru-central1')
    bucket = os.getenv('S3_BUCKET')
    key = 'prepared/train.csv'
    
    print(f"Чтение {key} из {bucket}...")
    obj = s3.get_object(Bucket=bucket, Key=key)
    df = pd.read_csv(obj['Body'])
    print( df.shape)

    df_clean = df[(df['price'] >= 10) & (df['price'] <= 2000)].copy()
    X = df_clean.drop(columns=['price', 'listing_id', 'snapshot_date', 'latitude', 'longitude'])
    y = df_clean['price']
    y_log = np.log1p(y)

    X_train, X_test, y_train_log, y_test = train_test_split(X, y_log, test_size=0.2, random_state=42)

    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()

    # Pipeline
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)])

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', HistGradientBoostingRegressor(max_iter=100, max_depth=10, random_state=42))])

    # модель
    pipeline.fit(X_train, y_train_log)
    
    # оценки
    predictions_log = pipeline.predict(X_test)
    predictions_real = np.expm1(predictions_log)
    y_test_real = np.expm1(y_test)
    r2 = r2_score(y_test_real, predictions_real)
    print(f"R2 {r2:.2f}")

    # сохранение  в папку models/
    os.makedirs('models', exist_ok=True)
    model_path = 'models/model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)
    print(f"Модель сохранена в {model_path}")

if __name__ == "__main__":
    main()