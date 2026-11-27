"""
api/index.py

FastAPI backend for Render, Vercel, and local deployment.
Provides stateless HMAC-signed authentication (login/register/demo session),
product price prediction, catalog management, and static asset delivery.
"""

import base64
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Ensure root directory is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from fastapi import Depends, FastAPI, HTTPException, Header, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.predict import CURRENCY_RATES, PricePredictionEngine, get_prediction_engine

MODEL_PATH = os.path.join(str(BASE_DIR), "models", "price_prediction_pipeline.joblib")
AUTH_SECRET = os.getenv("AUTH_SECRET", "pricepredict-ai-default-signing-key-2026")
TOKEN_TTL_SECONDS = int(os.getenv("TOKEN_TTL_SECONDS", str(30 * 24 * 3600)))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload ML model on server startup so first requests are fast on Render."""
    if os.path.exists(MODEL_PATH):
        try:
            get_prediction_engine(MODEL_PATH)
        except Exception as exc:
            print(f"[STARTUP WARNING] Failed to preload prediction engine: {exc}")
    yield


app = FastAPI(
    title="E-Commerce Price Predictor API",
    description="Production AI/ML API for real-time marketplace price estimation (Render + Vercel).",
    version="1.1.0",
    lifespan=lifespan,
)


def _parse_allowed_origins() -> List[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


ALLOWED_ORIGINS = _parse_allowed_origins()

# Enable CORS for Vercel frontend -> Render backend cross-origin requests.
# Note: When allow_origins=["*"], browsers disallow allow_credentials=True;
# our API uses Authorization: Bearer headers (not cookies), so False is standard.
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=("*" not in ALLOWED_ORIGINS),
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD"],
    allow_headers=["*"],
)

# In-memory authentication store (supplemented by stateless HMAC tokens)
ACTIVE_SESSIONS: Dict[str, Dict[str, Any]] = {}
USER_DATABASE: Dict[str, Dict[str, Any]] = {
    "admin@ecommerce.ai": {
        "name": "Admin User",
        "password": "password123",
        "role": "Administrator",
    },
    "demo@ecommerce.ai": {
        "name": "Demo Analyst",
        "password": "password123",
        "role": "Pricing Analyst",
    },
}

# Pre-populate demo session for direct token access
DEMO_TOKEN = "demo-session-token-ecommerce-2026"
ACTIVE_SESSIONS[DEMO_TOKEN] = {
    "email": "demo@ecommerce.ai",
    "name": "Demo Analyst",
    "role": "Pricing Analyst",
}


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def create_signed_token(user_info: Dict[str, Any]) -> str:
    """Creates a stateless HMAC-SHA256 signed bearer token that survives server restarts."""
    payload = {
        "email": user_info["email"],
        "name": user_info["name"],
        "role": user_info["role"],
        "exp": int(time.time()) + TOKEN_TTL_SECONDS,
        "jti": secrets.token_hex(8),
    }
    payload_b64 = _b64url_encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    sig = hmac.new(
        AUTH_SECRET.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256
    ).digest()
    return f"{payload_b64}.{_b64url_encode(sig)}"


def decode_signed_token(token: str) -> Optional[Dict[str, Any]]:
    """Verifies an HMAC-SHA256 signed bearer token and returns user claims if valid."""
    if "." not in token:
        return None
    parts = token.split(".", 1)
    if len(parts) != 2:
        return None
    payload_b64, sig_b64 = parts
    expected_sig = hmac.new(
        AUTH_SECRET.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256
    ).digest()
    try:
        provided_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            return None
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return {
            "email": payload["email"],
            "name": payload["name"],
            "role": payload["role"],
        }
    except Exception:
        return None


# ---------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------
class LoginRequest(BaseModel):
    email: str = Field(..., example="demo@ecommerce.ai")
    password: str = Field(..., example="password123")


class RegisterRequest(BaseModel):
    name: str = Field(..., example="Jane Doe")
    email: str = Field(..., example="jane@ecommerce.ai")
    password: str = Field(..., example="password123")


class PredictRequest(BaseModel):
    title: str = Field(..., example="RoadPro RP-100C 10' AM/FM Antenna Coaxial Cable")
    brand: Optional[str] = Field("", example="RoadPro")
    weight: Optional[str] = Field("", example="3.2 ounces")
    dimensions: Optional[str] = Field("", example="5 x 5 x 5 inches")
    screen_size: Optional[str] = Field("", example="15.6 inches")
    specifications: Optional[Union[str, List[Dict[str, Any]]]] = Field("", example="Color: Black, Material: Copper")
    highlights: Optional[str] = Field("", example="RG-58A/U Coax Cable with PL-259 to Motorola Plug")
    rating: Optional[float] = Field(None, example=4.7)
    currency: Optional[str] = Field("USD", example="USD")


class AddProductRequest(PredictRequest):
    notes: Optional[str] = Field("", example="Catalog listing")


# In-memory store for newly added products
ADDED_PRODUCTS: List[Dict[str, Any]] = []


# ---------------------------------------------------------
# Dependency: Authentication Verifier
# ---------------------------------------------------------
def verify_token(authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    """Validates authorization token (stateless HMAC token or active session)."""
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please log in.",
        )

    token = authorization.replace("Bearer ", "").strip()
    if token in ACTIVE_SESSIONS:
        return ACTIVE_SESSIONS[token]

    claims = decode_signed_token(token)
    if claims is not None:
        return claims

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Session expired or invalid. Please log in again.",
    )


# ---------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------
@app.api_route("/api/health", methods=["GET", "HEAD"])
def health_check():
    """Health status and model metadata check (supports Render GET/HEAD probes)."""
    is_trained = os.path.exists(MODEL_PATH)
    return {
        "status": "healthy",
        "service": "E-Commerce Price Predictor",
        "model_loaded": is_trained,
        "platform": os.getenv("RENDER_SERVICE_NAME", "FastAPI"),
    }


@app.post("/api/login")
def login(req: LoginRequest):
    """Authenticate user with email/password or automatically register on valid format."""
    email_clean = req.email.strip().lower()
    password = req.password.strip()

    if not email_clean or not password:
        raise HTTPException(status_code=400, detail="Email and password cannot be empty.")

    # Check known user
    user = USER_DATABASE.get(email_clean)
    if user:
        if user["password"] != password:
            raise HTTPException(status_code=401, detail="Invalid password. Try 'password123' for demo accounts.")
    else:
        # Auto-provision new account for seamless user onboarding
        user = {
            "name": email_clean.split("@")[0].capitalize(),
            "password": password,
            "role": "Member",
        }
        USER_DATABASE[email_clean] = user

    session_user = {
        "email": email_clean,
        "name": user["name"],
        "role": user["role"],
    }
    token = create_signed_token(session_user)
    ACTIVE_SESSIONS[token] = session_user

    return {
        "success": True,
        "token": token,
        "user": session_user,
    }


@app.post("/api/register")
def register(req: RegisterRequest):
    """Explicitly register a new user account."""
    email_clean = req.email.strip().lower()
    if "@" not in email_clean:
        raise HTTPException(status_code=400, detail="Invalid email address.")

    USER_DATABASE[email_clean] = {
        "name": req.name.strip(),
        "password": req.password.strip(),
        "role": "Member",
    }
    session_user = {
        "email": email_clean,
        "name": req.name.strip(),
        "role": "Member",
    }
    token = create_signed_token(session_user)
    ACTIVE_SESSIONS[token] = session_user

    return {
        "success": True,
        "token": token,
        "user": session_user,
    }


@app.get("/api/me")
def get_current_user(user: Dict[str, Any] = Depends(verify_token)):
    """Returns currently authenticated user profile."""
    return {"user": user}


def synthesize_english_specs(req: PredictRequest) -> str:
    """Combines individual normal English specifications into a clean multiline specification string."""
    parts = []
    if req.weight and req.weight.strip():
        parts.append(f"Item Weight: {req.weight.strip()}")
    if req.dimensions and req.dimensions.strip():
        parts.append(f"Product Dimensions: {req.dimensions.strip()}")
    if req.screen_size and req.screen_size.strip():
        parts.append(f"Screen Size: {req.screen_size.strip()}")
    if req.specifications:
        if isinstance(req.specifications, str) and req.specifications.strip():
            parts.append(req.specifications.strip())
        elif isinstance(req.specifications, list):
            for item in req.specifications:
                if isinstance(item, dict):
                    for k, v in item.items():
                        parts.append(f"{k}: {v}")
    return "\n".join(parts)


@app.post("/api/predict")
def predict(req: PredictRequest, user: Dict[str, Any] = Depends(verify_token)):
    """
    Protected product price prediction endpoint.
    Accepts title, brand, weight, dimensions, screen size, specs, highlights, rating, and currency.
    """
    model_path = os.path.join(str(BASE_DIR), "models/price_prediction_pipeline.joblib")
    if not os.path.exists(model_path):
        raise HTTPException(
            status_code=500,
            detail="Model pipeline has not been trained yet. Please run src/train.py first.",
        )

    try:
        engine = get_prediction_engine(model_path)
        combined_specs = synthesize_english_specs(req)
        result = engine.predict(
            title=req.title,
            brand=req.brand or "",
            specifications=combined_specs,
            highlights=req.highlights or "",
            rating=req.rating,
            currency=req.currency or "USD",
        )
        return {"success": True, "result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/api/products")
def add_new_product(req: AddProductRequest, user: Dict[str, Any] = Depends(verify_token)):
    """
    Adds a new product to the catalog, predicts its expected price,
    and saves it to the user's saved products history.
    """
    model_path = os.path.join(str(BASE_DIR), "models/price_prediction_pipeline.joblib")
    if not os.path.exists(model_path):
        raise HTTPException(status_code=500, detail="Model pipeline not found.")

    try:
        engine = get_prediction_engine(model_path)
        combined_specs = synthesize_english_specs(req)
        pred_res = engine.predict(
            title=req.title,
            brand=req.brand or "",
            specifications=combined_specs,
            highlights=req.highlights or "",
            rating=req.rating,
            currency=req.currency or "USD",
        )

        import time
        prod_id = f"prod_{secrets.token_hex(4)}"
        new_prod = {
            "id": prod_id,
            "title": req.title.strip(),
            "brand": req.brand.strip() if req.brand else pred_res["features_extracted"]["cleaned_brand"],
            "weight": req.weight.strip() if req.weight else "",
            "dimensions": req.dimensions.strip() if req.dimensions else "",
            "screen_size": req.screen_size.strip() if req.screen_size else "",
            "specifications": req.specifications or "",
            "highlights": req.highlights or "",
            "rating": req.rating if req.rating is not None else 0.0,
            "predicted_price": pred_res["predicted_price"],
            "currency_symbol": pred_res["currency_symbol"],
            "currency_code": pred_res["currency_code"],
            "confidence_range": pred_res["confidence_range"],
            "created_by": user["email"],
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        ADDED_PRODUCTS.insert(0, new_prod)
        return {"success": True, "product": new_prod, "prediction": pred_res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error adding product: {str(e)}")


@app.get("/api/products")
def list_added_products(user: Dict[str, Any] = Depends(verify_token)):
    """Returns list of products added and predicted by users."""
    return {"success": True, "products": ADDED_PRODUCTS}


@app.delete("/api/products/{product_id}")
def delete_added_product(product_id: str, user: Dict[str, Any] = Depends(verify_token)):
    """Deletes an added product from the saved catalog."""
    global ADDED_PRODUCTS
    initial_len = len(ADDED_PRODUCTS)
    ADDED_PRODUCTS = [p for p in ADDED_PRODUCTS if p["id"] != product_id]
    if len(ADDED_PRODUCTS) == initial_len:
        raise HTTPException(status_code=404, detail="Product not found.")
    return {"success": True, "deleted_id": product_id}


@app.get("/api/samples")
def get_sample_products():
    """Returns curated product templates with specifications in plain English words."""
    return [
        {
            "category": "Automotive & Audio",
            "title": "RoadPro RP-100C 10' AM/FM Antenna Coaxial Cable",
            "brand": "RoadPro",
            "weight": "3.2 ounces",
            "dimensions": "5 x 5 x 5 inches",
            "screen_size": "",
            "specs": "Color: Black\nConnector: PL-259 to Motorola Plug\nCable Type: RG-58A/U Coaxial",
            "highlights": "10 foot heavy-duty AM/FM antenna coaxial cable\nHigh durability weather-resistant black outer jacket\nPlug and play automotive replacement",
            "rating": 4.7,
        },
        {
            "category": "Gaming & PC Tech",
            "title": "HyperNova Pro Wireless Optical Gaming Mouse 16000 DPI Ultra Lightweight",
            "brand": "HyperNova",
            "weight": "2.4 ounces",
            "dimensions": "4.9 x 2.6 x 1.6 inches",
            "screen_size": "",
            "specs": "Connectivity: 2.4GHz Wireless\nSensitivity: 16,000 DPI Optical Sensor\nBattery Life: 60 hours continuous\nLighting: Dynamic RGB Lighting",
            "highlights": "Ultra-lightweight honeycomb ergonomic chassis\nZero latency wireless optical tracking\nRechargeable fast-charging battery with braided USB-C cable",
            "rating": 4.5,
        },
        {
            "category": "Enterprise Electronics",
            "title": "Cisco 3825 Voice Bundle Router CISCO3825-SRST/K9 Gigabit Security",
            "brand": "Cisco",
            "weight": "45 pounds",
            "dimensions": "17.5 x 18.2 x 5.2 inches",
            "screen_size": "",
            "specs": "Form Factor: Rack Mountable Modular Chassis\nPorts: Dual Gigabit Ethernet\nSecurity: Hardware VPN Accelerator\nPower: Redundant Power Supply Support",
            "highlights": "Modular enterprise security routing platform\nIntegrated Voice, Video, and Data routing engine\nEngineered for high-availability enterprise environments",
            "rating": 4.8,
        },
        {
            "category": "Sportswear & Apparel",
            "title": "Nike Men's Legend Short Sleeve Dri-FIT Athletic Training T-Shirt",
            "brand": "Nike",
            "weight": "5.6 ounces",
            "dimensions": "10 x 8 x 1 inches",
            "screen_size": "",
            "specs": "Material: 100% Breathable Polyester\nFit: Standard Athletic Fit\nCare: Machine Washable\nFabric: Moisture-wicking Dri-FIT jersey",
            "highlights": "Dri-FIT technology wicks sweat away from skin to keep you cool and dry\nLightweight microfiber construction prevents chafing\nRibbed crew neck with interior taping for durability",
            "rating": 4.6,
        },
    ]


# ---------------------------------------------------------
# Static File Mounting for Local & Full-Stack Render Deployment
# ---------------------------------------------------------
public_path = os.path.join(str(BASE_DIR), "public")
if os.path.exists(public_path):
    app.mount("/static", StaticFiles(directory=public_path), name="static")

    @app.api_route("/", methods=["GET", "HEAD"])
    def serve_frontend():
        index_file = os.path.join(public_path, "index.html")
        if os.path.exists(index_file):
            return FileResponse(index_file)
        return {"message": "E-Commerce Price Predictor API is operational. Visit /docs for Swagger UI."}

    @app.get("/{asset_name}")
    def serve_root_asset(asset_name: str):
        """Serve root-level static assets (style.css, app.js, config.js) to match Vercel CDN paths."""
        allowed_assets = {"style.css", "app.js", "config.js", "favicon.ico", "index.html"}
        if asset_name in allowed_assets:
            asset_file = os.path.join(public_path, asset_name)
            if os.path.exists(asset_file):
                return FileResponse(asset_file)
        raise HTTPException(status_code=404, detail="Not Found")
