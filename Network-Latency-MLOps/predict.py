
import argparse
import pandas as pd
import joblib
import os

BASE = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE, "artifacts", "final_pipeline.joblib"
)

RAW_FEATURES = [
    "concurrent_sessions",
    "uplink_utilization",
    "available_capacity",
    "packet_loss",
    "background_traffic",
    "access_point_load",
    "redundancy_available",
    "exam_session"
]

MODEL_FEATURES = RAW_FEATURES + [
    "sessions_per_100_mbps",
    "background_capacity_ratio",
    "combined_congestion"
]


def create_features(df):

    result = df[RAW_FEATURES].copy()

    result["sessions_per_100_mbps"] = (
        result["concurrent_sessions"] /
        (result["available_capacity"] / 100)
    )

    result["background_capacity_ratio"] = (
        result["background_traffic"] /
        result["available_capacity"]
    )

    result["combined_congestion"] = (
        result["uplink_utilization"] / 100
    ) * (result["access_point_load"] / 100)

    return result[MODEL_FEATURES]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    df = pd.read_csv(args.input)

    missing = [c for c in RAW_FEATURES if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if not df["packet_loss"].between(0, 8).all():
        raise ValueError("Packet loss must be between 0 and 8")

    if not df["available_capacity"].between(100, 1000).all():
        raise ValueError("Available capacity must be between 100 and 1000")

    if not df["concurrent_sessions"].between(20, 1000).all():
        raise ValueError("Invalid concurrent sessions")

    if not df["uplink_utilization"].between(10, 100).all():
        raise ValueError("Invalid uplink utilization")

    if not df["background_traffic"].between(0, 300).all():
        raise ValueError("Invalid background traffic")

    if not df["access_point_load"].between(10, 100).all():
        raise ValueError("Invalid access point load")

    if not df["redundancy_available"].isin([0, 1]).all():
        raise ValueError("Invalid redundancy value")

    if not df["exam_session"].isin([0, 1]).all():
        raise ValueError("Invalid exam session value")

    model = joblib.load(MODEL_PATH)

    predictions = model.predict(create_features(df))

    output = pd.DataFrame({
        "record_id": (
            df["record_id"] if "record_id" in df
            else range(len(df))
        ),
        "prediction": predictions
    })

    output["result"] = output["prediction"].map({
        1: "Latency Breach Risk",
        0: "Network Stable"
    })

    output.to_csv(args.output, index=False)

    print("Predictions saved to:", args.output)


if __name__ == "__main__":
    main()
