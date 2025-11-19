# ml_predictor/predictor.py
import pandas as pd
import joblib
import numpy as np
from train_model_improved import add_features

class MLPredictor:
    def __init__(self, model_path="model.pkl"):
        data = joblib.load(model_path)
        self.model = data["model"]
        self.scaler = data.get("scaler")
        self.features = data.get("features", [])
        self.task = data.get("task", "regression")
    
    def predict(self, data: pd.DataFrame):
        data = data.sort_values('timestamp').reset_index(drop=True)
        data = add_features(data, max_lag=24, roll_windows=(3, 6, 12, 24))
        X = data.drop(['timestamp', 'replicas'], axis=1, errors='ignore')
        if self.features:
            X = X[self.features]
        if self.scaler:
            X = pd.DataFrame(self.scaler.transform(X), columns=X.columns)
        preds = self.model.predict(X)
        return preds

if __name__ == "__main__":
    from pathlib import Path
    data_file = Path(__file__).parent / "data" / "metrics.csv"
    data = pd.read_csv(data_file, parse_dates=['timestamp'])
    predictor = MLPredictor()
    predictions = predictor.predict(data)
    print("Predictions (replica count):")
    print(predictions[:20])
