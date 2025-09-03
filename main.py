import os
import random
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List

# === Environment Variables ===
mocked_app_id = "default-app-id"
APP_ID = os.environ.get("APP_ID", mocked_app_id)

# === FastAPI App Initialization ===
app = FastAPI(
    title="Real-Time Fraud Detection API",
    description="A microservice for detecting fraudulent transactions using a simplified ML model.",
    version="1.0.0",
)

# === CORS Middleware ===
origins = ["*"]  # Allow all origins for demo; restrict in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === In-Memory Database (Mock instead of Firestore) ===
in_memory_transactions: List[dict] = []

# === Pydantic Model for Request Body ===
class Transaction(BaseModel):
    userId: str
    amount: float = Field(..., gt=0, description="Transaction amount, must be greater than 0")
    location: str
    timestamp: Optional[datetime] = None

# === ML Model Simulation: Simplified Isolation Forest-like algorithm ===
def predict_fraud(transaction: Transaction, fraud_threshold: float = 0.95) -> bool:
    """
    Simulates the core logic of a real-time anomaly detection model.
    A simple statistical-based approach to determine if a transaction is fraudulent.
    """
    amount_factor = 0.4 if transaction.amount > 500 else 0.1
    location_factor = 0.5 if transaction.location.lower() == 'unknown' else 0.1
    fraud_score = amount_factor + location_factor + (random.random() * 0.1)
    return fraud_score >= fraud_threshold

# === API Endpoints ===
@app.get("/")
async def read_root():
    """Health check endpoint to ensure the API is running."""
    return {"status": "healthy", "service": "fraud_detection_api"}

@app.post("/transactions")
async def receive_transaction(transaction: Transaction):
    """
    Receives a new transaction, runs the fraud detection model,
    and stores the result in memory.
    """
    transaction.timestamp = datetime.utcnow()
    is_fraudulent = predict_fraud(transaction)

    transaction_data = transaction.dict()
    transaction_data["is_fraudulent"] = is_fraudulent
    transaction_data["is_reviewed"] = False

    in_memory_transactions.append(transaction_data)

    return {
        "status": "success",
        "message": "Transaction processed successfully",
        "is_fraudulent": is_fraudulent,
    }

@app.get("/transactions")
async def list_transactions():
    """Returns all stored transactions (in-memory)."""
    return {"transactions": in_memory_transactions}
