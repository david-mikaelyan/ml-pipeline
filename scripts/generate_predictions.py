import os
import sys
import pickle
import numpy as np
import pandas as pd

# Добавляем корень проекта в sys.path, чтобы работал импорт src.*
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.train import load_data_from_s3, DROP_COLS


def get_df():
    if os.path.exists("data/train.csv"):
        return pd.read_csv("data/train.csv")
    return load_data_from_s3()


def main():
    os.makedirs("examples", exist_ok=True)
    df = get_df()
    df_clean = df[(df["price"] >= 10) & (df["price"] <= 2000)].copy()

    with open("models/model.pkl", "rb") as f:
        model = pickle.load(f)

    # Baseline: случайная выборка
    baseline = df_clean.sample(n=min(200, len(df_clean)), random_state=42).copy()
    X_base = baseline.drop(columns=DROP_COLS)
    baseline["predicted_price"] = np.expm1(model.predict(X_base))

    # New: выборка с другой структурой (более вместительные объекты)
    threshold = df_clean["accommodates"].median()
    new_df = df_clean[df_clean["accommodates"] > threshold]
    if len(new_df) < 50:
        new_df = df_clean
    new_df = new_df.sample(n=min(200, len(new_df)), random_state=123).copy()
    X_new = new_df.drop(columns=DROP_COLS)
    new_df["predicted_price"] = np.expm1(model.predict(X_new))

    keep_cols = ["predicted_price", "accommodates", "bedrooms", "bathrooms", "minimum_nights", "room_type"]
    keep_cols = [c for c in keep_cols if c in baseline.columns]

    baseline[keep_cols].to_csv("examples/predictions_baseline.csv", index=False)
    new_df[keep_cols].to_csv("examples/predictions_new.csv", index=False)

    print("Baseline:", baseline.shape, "-> examples/predictions_baseline.csv")
    print("New:", new_df.shape, "-> examples/predictions_new.csv")


if __name__ == "__main__":
    main()
