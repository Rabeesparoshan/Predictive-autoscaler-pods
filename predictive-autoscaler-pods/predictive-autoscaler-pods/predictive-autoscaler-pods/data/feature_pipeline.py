# feature_pipeline.py
# -------------------
# Preprocessing functions for predictive autoscaler

import pandas as pd

def create_lags(df, columns, lags=3):
    """
    Creates lag features for time-series data.
    Example: if lags=3, cpu_usage_lag1, cpu_usage_lag2, cpu_usage_lag3
    """
    for col in columns:
        for lag in range(1, lags+1):
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
    df = df.dropna()
    return df
