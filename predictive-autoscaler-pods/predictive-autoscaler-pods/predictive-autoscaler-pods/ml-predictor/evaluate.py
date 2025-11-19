import math
from pathlib import Path
import pandas as pd
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder
from train_model_improved import engineer_features, clean_data, prepare_xy

DATA_PATH = Path(__file__).parent / "data" / "metrics.csv"
MODEL_PATH = Path(__file__).parent / "model.pkl"

def main():
    if not MODEL_PATH.exists():
        print("model.pkl not found")
        return
    
    print("Loading model...")
    data = joblib.load(MODEL_PATH)
    model = data["model"]
    scaler = data.get("scaler")
    features = data.get("features", [])
    model_name = data.get("model_name", "Unknown")
    
    print("Loading and preparing data...")
    df = pd.read_csv(DATA_PATH, parse_dates=['timestamp'])
    df = clean_data(df)
    df = engineer_features(df, max_lag=36, roll_windows=(3, 5, 7, 14))
    X, y = prepare_xy(df)
    
    # Time-series split (same as training)
    n = len(X)
    split1 = int(n * 0.60)
    split2 = int(n * 0.80)
    
    X_test = X.iloc[split2:].reset_index(drop=True)
    y_test = y.iloc[split2:].reset_index(drop=True)
    
    # Select features
    if features:
        X_test = X_test[features]
    
    # Scale
    if scaler:
        X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    
    # Predict
    if isinstance(model, tuple):
        ml_model, le = model
        preds_enc = ml_model.predict(X_test)
        preds = le.inverse_transform(preds_enc)
    else:
        preds = model.predict(X_test)
    
    # Evaluate
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average='weighted', zero_division=0)
    mae = mean_absolute_error(y_test, preds)
    rmse = math.sqrt(mean_squared_error(y_test, preds))
    
    print(f"\n{'=' * 60}")
    print(f"EVALUATION RESULTS (Test Set)")
    print(f"{'=' * 60}")
    print(f"Model: {model_name}")
    print(f"Test samples: {len(y_test)}")
    print(f"Accuracy:  {acc:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"MAE:       {mae:.4f}")
    print(f"RMSE:      {rmse:.4f}")

if __name__ == "__main__":
    main()