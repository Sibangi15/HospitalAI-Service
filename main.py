from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

# Load model
model = joblib.load("inventory_model.pkl")

# Load encoders
label_encoders = joblib.load("label_encoders.pkl")


class InventoryInput(BaseModel):
    hospital_id: str
    hospital_type: str
    medicine_name: str
    current_stock: int
    threshold_limit: int
    avg_daily_usage: int
    weekly_usage: int
    monthly_usage: int
    season: str
    emergency_cases: int
    expiry_risk: float
    vendor_delay_days: int


@app.get("/")
def home():
    return {"message": "Inventory AI Service Running"}


@app.post("/predict")
def predict(data: InventoryInput):

    input_dict = data.dict()

    # Encode categorical values
    for column in [
        "hospital_id",
        "hospital_type",
        "medicine_name",
        "season"
    ]:
        encoder = label_encoders[column]

        input_dict[column] = encoder.transform(
            [input_dict[column]]
        )[0]

    # Convert to DataFrame
    input_df = pd.DataFrame([input_dict])

    # Predict
    prediction = model.predict(input_df)[0]

    return {
        "recommended_reorder_quantity": int(prediction)
    }