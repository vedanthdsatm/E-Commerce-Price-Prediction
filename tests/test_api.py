"""
tests/test_api.py

Automated integration tests for FastAPI backend:
Authentication endpoints, token verification, and price prediction.
"""

import pytest
from fastapi.testclient import TestClient
from api.index import app

client = TestClient(app)


def test_health_check():
    """Verify health check endpoint returns 200 OK and model status."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_login_demo_user():
    """Verify demo login succeeds and returns session token."""
    response = client.post("/api/login", json={
        "email": "demo@ecommerce.ai",
        "password": "password123"
    })
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert "token" in data
    assert data["user"]["email"] == "demo@ecommerce.ai"


def test_login_invalid_password():
    """Verify wrong password returns 401 Unauthorized."""
    response = client.post("/api/login", json={
        "email": "demo@ecommerce.ai",
        "password": "wrongpassword"
    })
    assert response.status_code == 401


def test_register_new_user():
    """Verify new user registration issues session token."""
    response = client.post("/api/register", json={
        "name": "Alex Taylor",
        "email": "alex.taylor@test.com",
        "password": "securepass123"
    })
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert "token" in data
    assert data["user"]["name"] == "Alex Taylor"


def test_predict_requires_auth():
    """Verify predict endpoint rejects unauthorized requests with 401."""
    response = client.post("/api/predict", json={
        "title": "RoadPro RP-100C Antenna Cable"
    })
    assert response.status_code == 401


def test_predict_authorized_success():
    """Verify predict endpoint succeeds with valid bearer token."""
    # 1. Login to get token
    login_res = client.post("/api/login", json={
        "email": "demo@ecommerce.ai",
        "password": "password123"
    })
    token = login_res.json()["token"]

    # 2. Call prediction
    pred_res = client.post(
        "/api/predict",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "title": "RoadPro RP-100C 10' AM/FM Antenna Coaxial Cable",
            "brand": "RoadPro",
            "specifications": "[{'Brand': 'RoadPro'}, {'Item Weight': '3.2 ounces'}]",
            "rating": 4.7,
            "currency": "USD"
        }
    )
    assert pred_res.status_code == 200
    data = pred_res.json()
    assert data["success"] is True
    result = data["result"]
    assert result["predicted_price"] > 0
    assert result["currency_symbol"] == "$"
    assert "confidence_range" in result


def test_sample_products_endpoint():
    """Verify sample products endpoint returns pre-configured templates."""
    response = client.get("/api/samples")
    assert response.status_code == 200
    samples = response.json()
    assert len(samples) >= 3
    assert "title" in samples[0]


def test_add_and_manage_new_product_with_english_specs():
    """Verify adding a new product with plain English specifications and dimensions."""
    # 1. Login
    login_res = client.post("/api/login", json={
        "email": "demo@ecommerce.ai",
        "password": "password123"
    })
    token = login_res.json()["token"]
    headers = {"Authorization": f"Bearer {token}"}

    # 2. Add product with plain English dimensions and specs
    add_res = client.post(
        "/api/products",
        headers=headers,
        json={
            "title": "Sony WH-1000XM5 Wireless Noise Canceling Headphones",
            "brand": "Sony",
            "weight": "8.8 ounces",
            "dimensions": "8.9 x 3.0 x 10.3 inches",
            "screen_size": "",
            "specifications": "Color: Midnight Blue\nConnectivity: Bluetooth 5.2\nBattery Life: 30 hours\nNoise Cancelling: Auto NC Optimizer",
            "highlights": "Industry-leading noise cancellation\nCrystal clear hands-free calling\nUltra-comfortable lightweight design",
            "rating": 4.8,
            "currency": "USD"
        }
    )
    assert add_res.status_code == 200
    data = add_res.json()
    assert data["success"] is True
    product = data["product"]
    assert product["title"].startswith("Sony WH-1000XM5")
    assert product["weight"] == "8.8 ounces"
    assert product["dimensions"] == "8.9 x 3.0 x 10.3 inches"
    assert product["predicted_price"] > 0
    assert "confidence_range" in product
    prod_id = product["id"]

    # 3. Verify it appears in GET /api/products
    list_res = client.get("/api/products", headers=headers)
    assert list_res.status_code == 200
    products = list_res.json()["products"]
    assert any(p["id"] == prod_id for p in products)

    # 4. Delete the product
    del_res = client.delete(f"/api/products/{prod_id}", headers=headers)
    assert del_res.status_code == 200
    assert del_res.json()["success"] is True

    # 5. Confirm deletion
    list_res_after = client.get("/api/products", headers=headers)
    products_after = list_res_after.json()["products"]
    assert not any(p["id"] == prod_id for p in products_after)

