
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import joblib
from pathlib import Path
from sklearn.pipeline import Pipeline

# --------------------------------
# Application Configuration
# --------------------------------

app = FastAPI(
    title="Customer Churn Prediction API",
    description="ML-powered customer churn prediction system",
    version="1.0.0"
)

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------
# Load Trained Models
# --------------------------------

try:
    model = joblib.load(
        ROOT / "models" / "best_churn_model.pkl"
    )

    preprocessor = joblib.load(
        ROOT / "models" / "preprocessor.pkl"
    )

    print("Model loaded successfully!")
    print("Preprocessor loaded successfully!")

except Exception as e:
    raise RuntimeError(f"Error loading model artifacts: {e}")


# --------------------------------
# Customer Input Schema
# --------------------------------

class CustomerData(BaseModel):

    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0, le=72)

    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str

    Contract: str
    PaperlessBilling: str
    PaymentMethod: str

    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


# --------------------------------
# Check Whether Model Has Pipeline
# --------------------------------

def predict_with_correct_preprocessing(input_df):

    # If the saved model already contains a
    # preprocessing pipeline, pass raw data.

    if isinstance(model, Pipeline):

        return model.predict_proba(input_df)[0][1]

    # Otherwise, use the separately saved
    # preprocessor before making predictions.

    processed_data = preprocessor.transform(input_df)

    return model.predict_proba(processed_data)[0][1]


# --------------------------------
# Home Endpoint
# --------------------------------

@app.get("/")
def home():

    return {
        "message": "Customer Churn Prediction API is running",
        "status": "active"
    }


# --------------------------------
# Health Check
# --------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None
    }


# --------------------------------
# Churn Prediction Endpoint
# --------------------------------

@app.post("/predict")
def predict_churn(customer: CustomerData):

    try:

        # Convert customer input into DataFrame

        input_df = pd.DataFrame(
            [customer.model_dump()]
        )

        # Predict using the correct preprocessing path

        probability = float(
            predict_with_correct_preprocessing(input_df)
        )

        # Determine risk level

        if probability >= 0.70:
            risk = "High Risk"

        elif probability >= 0.40:
            risk = "Medium Risk"

        else:
            risk = "Low Risk"

        # Return prediction

        return {
            "churn_probability": round(probability, 4),

            "churn_percentage": round(
                probability * 100, 2
            ),

            "risk_level": risk,

            "prediction": (
                "Likely to Churn"
                if probability >= 0.50
                else "Likely to Stay"
            )
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
