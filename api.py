
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal
import pandas as pd
import joblib

# Initialize FastAPI
app = FastAPI(
    title="Banking Customer Churn Prediction API",
    description="Customer churn prediction using XGBoost",
    version="1.0.0"
)

# Load trained model
bundle = joblib.load(
    "artifacts/final_churn_model.joblib"
)

model = bundle["model"]
preprocessor = bundle["preprocessor"]
threshold = bundle["threshold"]
features = bundle["features"]


# Define customer input schema
class Customer(BaseModel):

    CreditScore: int = Field(ge=300, le=850)
    Geography: Literal["France", "Germany", "Spain"]
    Gender: Literal["Male", "Female"]
    Age: int = Field(ge=18, le=100)
    Tenure: int = Field(ge=0, le=10)
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(ge=1, le=4)
    HasCrCard: Literal[0, 1]
    IsActiveMember: Literal[0, 1]
    EstimatedSalary: float = Field(ge=0)


# Home endpoint
@app.get("/")
def home():

    return {
        "message": "Banking Customer Churn Prediction API",
        "model": "XGBoost",
        "status": "Running"
    }


# Health check endpoint
@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True
    }


# Prediction endpoint
@app.post("/predict")
def predict(customer: Customer):

    # Convert customer input into DataFrame
    data = pd.DataFrame([customer.model_dump()])

    # Arrange features
    data = data[features]

    # Apply preprocessing
    transformed_data = preprocessor.transform(data)

    # Predict probability
    probability = float(
        model.predict_proba(transformed_data)[0, 1]
    )

    # Apply optimized threshold
    prediction = int(probability >= threshold)

    return {
        "model": "XGBoost",
        "churn_probability": round(probability, 6),
        "retention_probability": round(1 - probability, 6),
        "threshold": round(threshold, 2),
        "predicted_class": prediction,
        "prediction": (
            "Likely to Churn"
            if prediction == 1
            else "Likely to Stay"
        )
    }
