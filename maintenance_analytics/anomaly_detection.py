
import numpy as np

def detect_anomalies(df, threshold=3.0):

    df = df.copy()

    sensor_columns = [
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    # Check required columns
    for col in sensor_columns:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    # Calculate Z-scores
    for col in sensor_columns:

        mean = df[col].mean()
        std = df[col].std()

        if std == 0 or np.isnan(std):
            std = 1

        z_col = col + "_Z"

        df[z_col] = (df[col] - mean) / std

    # Combined anomaly score
    z_columns = [
        col + "_Z" for col in sensor_columns
    ]

    df["Anomaly_Score"] = (
        df[z_columns].abs().sum(axis=1)
    )

    # Generate anomaly alerts
    df["Anomaly_Alert"] = (
        df[z_columns].abs().gt(threshold).any(axis=1)
    ).astype(int)

    return df
