import os
import pickle
import tempfile
import numpy as np
import pandas as pd
from src.train import prepare_data, build_pipeline, save_model
from tests.test_data import make_small_df


def _trained_pipeline():
    """обучение, возвращает pipeline, X_test, y_test"""
    df = make_small_df()
    X_train, X_test, y_train_log, y_test_log, num_f, cat_f = prepare_data(df)
    pipeline = build_pipeline(num_f, cat_f, max_iter=10, max_depth=3, learning_rate=0.1)
    pipeline.fit(X_train, y_train_log)
    return pipeline, X_test, y_test_log


def test_pipeline_predict_count():
    """предсказаня = количество строк X_test."""
    pipeline, X_test, _ = _trained_pipeline()
    preds = pipeline.predict(X_test)
    assert preds.shape == (len(X_test),)


def test_pipeline_predict_is_finite():
    
    pipeline, X_test, _ = _trained_pipeline()
    preds = pipeline.predict(X_test)
    assert np.all(np.isfinite(preds))


def test_pipeline_save_load_predictions_match():

    pipeline, X_test, _ = _trained_pipeline()
    preds_before = pipeline.predict(X_test)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "model.pkl")
        save_model(pipeline, path=path)

        with open(path, "rb") as f:
            loaded = pickle.load(f)

        preds_after = loaded.predict(X_test)
        assert np.allclose(preds_before, preds_after)