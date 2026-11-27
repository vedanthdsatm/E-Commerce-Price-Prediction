"""
main.py

Convenient local launcher for the E-Commerce Price Predictor Web Application.
Launches the FastAPI server and serves the modern authenticated UI on http://localhost:8000
"""

import sys
import os
import uvicorn

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0" if os.getenv("PORT") else "127.0.0.1")
    print("=" * 60)
    print("🏷️  E-COMMERCE PRICE PREDICTION SYSTEM")
    print(f"🚀  Starting server at: http://{host}:{port}")
    print("🔐  Demo login credentials:")
    print("    Email: demo@ecommerce.ai  |  Password: password123")
    print("    Email: admin@ecommerce.ai |  Password: password123")
    print("=" * 60)
    uvicorn.run("api.index:app", host=host, port=port, reload=False)
