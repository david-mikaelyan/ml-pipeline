import numpy as np
import pandas as pd
from src.train import prepare_data


def make_small_df():
    #  df для тестов
    return pd.DataFrame({
        "listing_id": list(range(10)),
        "snapshot_date": ["2024-01-01"] * 10,
        "latitude": [1.0] * 10,
        "longitude": [2.0] * 10,
        "price": [100, 200, 300, 50, 150, 250, 80, 120, 90, 210],
        "accommodates": [2, 3, 4, 1, 2, 3, 2, 2, 3, 4],
        "bedrooms": [1, 2, 2, 1, 1, 2, 1, 1, 2, 2],
        "neighbourhood_cleansed": ["A", "B", "A", "A", "B", "A", "B", "B", "A", "A"],
        "property_type": ["Apartment", "House", "Apartment", "Apartment",
                          "House", "Apartment", "House", "House", "Apartment", "Apartment"],})


def test_prepare_data_total_rows():
    # После split train + test = все строки исходного df.
    df = make_small_df()
    X_train, X_test, y_train, y_test, _, _ = prepare_data(df)
    assert len(X_train) + len(X_test) == 10
    assert len(X_train) == 8
    assert len(X_test) == 2


def test_prepare_data_filters_price():
    # Цены <10 и >2000 отфильтровываются
    df = make_small_df()
    df.loc[0, "price"] = 5
    df.loc[1, "price"] = 5000
    X_train, X_test, y_train, y_test, _, _ = prepare_data(df)
    assert len(X_train) + len(X_test) == 8


def test_prepare_data_log_target():
    # y_train_log меньше исходных цен
    df = make_small_df()
    _, _, y_train, _, _, _ = prepare_data(df)
    assert y_train.max() < 10


def test_prepare_data_feature_lists():
    
    df = make_small_df()
    _, _, _, _, numeric_features, categorical_features = prepare_data(df)
    assert "accommodates" in numeric_features
    assert "neighbourhood_cleansed" in categorical_features
    assert "property_type" in categorical_features
    assert set(numeric_features).isdisjoint(set(categorical_features))
