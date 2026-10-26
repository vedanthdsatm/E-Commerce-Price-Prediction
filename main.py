"""
main.py

Convenient local launcher for the E-Commerce Price Predictor Web Application.
Launches the FastAPI server and serves the modern authenticated UI on http://localhost:8000
"""

import sys
import os
import uvicorn

if __name__ == "__main__":
    print("=" * 60)
    print("🏷️  E-COMMERCE PRICE PREDICTION SYSTEM")
    print("🚀  Starting server at: http://localhost:8000")
    print("🔐  Demo login credentials:")
    print("    Email: demo@ecommerce.ai  |  Password: password123")
    print("    Email: admin@ecommerce.ai |  Password: password123")
    print("=" * 60)
    uvicorn.run("api.index:app", host="127.0.0.1", port=8000, reload=False)
