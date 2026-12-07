
from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import joblib
import os

BASE = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(
    os.path.join(BASE, "artifacts", "final_pipeline.joblib")
)

app = FastAPI(title="Network Latency Prediction API")


class NetworkInput(BaseModel):

    concurrent_sessions: int = Field(ge=20, le=1000)
    uplink_utilization: float = Field(ge=10, le=100)
    available_capacity: float = Field(ge=100, le=1000)
    packet_loss: float = Field(ge=0, le=8)
    background_traffic: float = Field(ge=0, le=300)
    access_point_load: float = Field(ge=10, le=100)
    redundancy_available: int = Field(ge=0, le=1)
    exam_session: int = Field(ge=0, le=1)


def create_features(df):

    df = df.copy()

    df["sessions_per_100_mbps"] = (
        df["concurrent_sessions"] /
        (df["available_capacity"] / 100)
    )

    df["background_capacity_ratio"] = (
        df["background_traffic"] /
        df["available_capacity"]
    )

    df["combined_congestion"] = (
        df["uplink_utilization"] / 100
    ) * (df["access_point_load"] / 100)

    return df[[
        "concurrent_sessions",
        "uplink_utilization",
        "available_capacity",
        "packet_loss",
        "background_traffic",
        "access_point_load",
        "redundancy_available",
        "exam_session",
        "sessions_per_100_mbps",
        "background_capacity_ratio",
        "combined_congestion"
    ]]


@app.get("/health")
def health():

    return {"status": "API is running"}


@app.post("/predict")
def predict(data: NetworkInput):

    df = pd.DataFrame([data.model_dump()])

    X = create_features(df)

    prediction = int(model.predict(X)[0])

    probability = float(model.predict_proba(X)[0][1])

    return {
        "prediction": prediction,
        "result": (
            "Latency Breach Risk"
            if prediction == 1
            else "Network Stable"
        ),
        "breach_probability": round(probability, 4)
    }
