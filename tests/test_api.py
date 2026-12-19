import numpy as np
from fastapi.testclient import TestClient
import src.api as api_module


class _FakeModel:
    """Мок-модель возвращает log-цена"""
    def predict(self, X):
        return np.array([1.0])


def test_predict_endpoint(monkeypatch):
    """POST predict возвращает 200 и predicted_price"""
    monkeypatch.setattr(api_module, "model", _FakeModel())

    client = TestClient(api_module.app)
    payload = {
        "accommodates": 2.0,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 2.0,
        "minimum_nights": 3.0,
        "neighbourhood_cleansed": "A",
        "property_type": "Apartment",
        "room_type": "Entire home/apt",
    }
    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert "predicted_price" in data
    # np.expm1(1.0) ≈ 1.718, округляется до 1.72
    assert abs(data["predicted_price"] - 1.72) < 0.05


def test_predict_endpoint_validation():
   
    client = TestClient(api_module.app)
    response = client.post("/predict", json={})
    assert response.status_code == 422