import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = Path(__file__).parent / "data" / "metrics.csv"

class TimeBasedPredictor:
    """Predict replicas based on time-of-day patterns (schedule-based)."""
    
    def fit(self, df):
        """Learn replica counts by hour and day-of-week."""
        df = df.copy()
        df['hour'] = df['timestamp'].dt.hour
        df['dow'] = df['timestamp'].dt.dayofweek
        
        # Average replicas by hour and day
        self.hour_pattern = df.groupby('hour')['replicas'].mean().round().astype(int)
        self.dow_pattern = df.groupby('dow')['replicas'].mean().round().astype(int)
        self.global_mean = df['replicas'].mean()
        
        print("Hour-of-day pattern (avg replicas):")
        print(self.hour_pattern)
        print("\nDay-of-week pattern (avg replicas):")
        print(self.dow_pattern)
        
        return self
    
    def predict(self, df):
        """Predict based on hour and day."""
        df = df.copy()
        df['hour'] = df['timestamp'].dt.hour
        df['dow'] = df['timestamp'].dt.dayofweek
        
        preds = []
        for _, row in df.iterrows():
            h = row['hour']
            d = row['dow']
            
            # Use hour pattern, fallback to day pattern
            if h in self.hour_pattern.index:
                pred = self.hour_pattern[h]
            elif d in self.dow_pattern.index:
                pred = self.dow_pattern[d]
            else:
                pred = int(self.global_mean)
            
            preds.append(pred)
        
        return np.array(preds)

def test_time_based():
    """Test time-based predictor."""
    from train_model_improved import evaluate_clf
    
    df = pd.read_csv(DATA_PATH, parse_dates=['timestamp'])
    
    n = len(df)
    split1 = int(n * 0.60)
    split2 = int(n * 0.80)
    
    df_train = df.iloc[:split1]
    df_test = df.iloc[split2:]
    y_test = df_test['replicas'].astype(int)
    
    print("=" * 60)
    print("TIME-BASED PREDICTOR (Schedule-Based)")
    print("=" * 60)
    print("\n1. Learning time patterns...")
    tbp = TimeBasedPredictor()
    tbp.fit(df_train)
    
    print("\n2. Testing on held-out test set...")
    preds = tbp.predict(df_test)
    
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
    import math
    
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average='weighted', zero_division=0)
    mae = mean_absolute_error(y_test, preds)
    rmse = math.sqrt(mean_squared_error(y_test, preds))
    
    print(f"\nResults:")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  F1-Score: {f1:.4f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    
    if acc > 0.4:
        print(f"\n✓ Time-based predictor works! Your autoscaler uses SCHEDULES, not metrics.")
    else:
        print(f"\n❌ Even time-based doesn't work. Replicas change randomly or via external API.")

if __name__ == "__main__":
    test_time_based()