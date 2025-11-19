import pandas as pd
import numpy as np
import joblib
import math
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from xgboost import XGBClassifier

DATA_PATH = Path(__file__).parent / "data" / "metrics.csv"

def clean_data(df):
    """Clean data for YOUR actual dataset schema."""
    df = df.copy()
    
    # Keep only rows with essential data
    required_cols = ['CPU', 'PackRecv', 'PodsNumber', 'CPUThreshold']
    df = df.dropna(subset=required_cols)
    
    # Convert Duration "HH:MM:SS" into seconds
    if 'Duration' in df.columns:
        df['DurationSeconds'] = pd.to_timedelta(df['Duration']).dt.total_seconds()
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    print(f"  After cleaning: {len(df)} rows × {df.shape[1]} cols")
    return df

def engineer_features(df, max_lag=12, roll_windows=(3, 5, 7)):
    """Create features from YOUR dataset."""
    df = df.copy()
    
    # Time-based features
    df['Hour'] = df['timestamp'].dt.hour
    df['DayOfWeek'] = df['timestamp'].dt.dayofweek
    df['Hour_sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
    df['Hour_cos'] = np.cos(2 * np.pi * df['Hour'] / 24)
    
    # Lag features for key metrics
    for lag in range(1, max_lag + 1):
        df[f'CPU_lag{lag}'] = df['CPU'].shift(lag)
        df[f'PackRecv_lag{lag}'] = df['PackRecv'].shift(lag)
        df[f'PodsNumber_lag{lag}'] = df['PodsNumber'].shift(lag)
    
    # Rolling statistics
    for window in roll_windows:
        df[f'CPU_roll_mean_{window}'] = df['CPU'].shift(1).rolling(window, min_periods=1).mean()
        df[f'CPU_roll_std_{window}'] = df['CPU'].shift(1).rolling(window, min_periods=1).std().fillna(0)
        df[f'PackRecv_roll_mean_{window}'] = df['PackRecv'].shift(1).rolling(window, min_periods=1).mean()
        df[f'PackRecv_roll_std_{window}'] = df['PackRecv'].shift(1).rolling(window, min_periods=1).std().fillna(0)
    
    # Interaction features
    df['CPU_PackRecv_ratio'] = (df['CPU'] + 1e-6) / (df['PackRecv'] + 1e-6)
    df['Load_Score'] = 0.6 * (df['CPU'] / (df['CPU'].max() + 1e-6)) + \
                       0.4 * (df['PackRecv'] / (df['PackRecv'].max() + 1e-6))
    
    # Difference features
    df['CPU_diff'] = df['CPU'].diff().fillna(0)
    df['PackRecv_diff'] = df['PackRecv'].diff().fillna(0)
    
    # Drop NaN rows from lag features
    df = df.dropna().reset_index(drop=True)
    
    print(f"  Features created: {df.shape[1]} total")
    return df

def prepare_xy(df):
    """Prepare X and y for modeling."""
    # Drop non-feature columns
    drop_cols = ['timestamp', 'Duration', 'Experiment', 'Type', 'InitialPodsNumber', 'StressUpRate']
    X = df.drop(columns=drop_cols, errors='ignore')
    y = df['PodsNumber'].astype(int)
    
    return X, y

def evaluate_clf(y_true, y_pred):
    """Evaluate classifier."""
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    return acc, f1, mae, rmse

def main():
    if not DATA_PATH.exists():
        print(f"❌ {DATA_PATH} not found")
        return
    
    print("=" * 70)
    print("ML PIPELINE FOR POD AUTOSCALING PREDICTION")
    print("=" * 70)
    
    # Load data
    print("\n1️⃣ LOADING DATA")
    print("-" * 70)
    df = pd.read_csv(DATA_PATH, sep="\t")
    print(f"Original data: {len(df)} rows × {df.shape[1]} cols")
    print(f"Columns: {df.columns.tolist()}")
    
    # Rename for consistency
    df.rename(columns={"Timestamp": "timestamp"}, inplace=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='%d-%m-%Y %H:%M', errors='coerce')
    
    # Clean data
    print("\n2️⃣ CLEANING DATA")
    print("-" * 70)
    df = clean_data(df)
    
    # Engineer features
    print("\n3️⃣ FEATURE ENGINEERING")
    print("-" * 70)
    print("Creating lag features, rolling stats, interactions...")
    df = engineer_features(df, max_lag=12, roll_windows=(3, 5, 7))
    
    # Prepare X, y
    print("\n4️⃣ PREPARING TRAIN/TEST SPLIT")
    print("-" * 70)
    X, y = prepare_xy(df)
    
    # Time-series split (NO SHUFFLE)
    n = len(X)
    train_size = int(n * 0.70)
    test_size = n - train_size
    
    X_train = X.iloc[:train_size].reset_index(drop=True)
    X_test = X.iloc[train_size:].reset_index(drop=True)
    y_train = y.iloc[:train_size].reset_index(drop=True)
    y_test = y.iloc[train_size:].reset_index(drop=True)
    
    print(f"Train: {len(X_train)} samples")
    print(f"Test:  {len(X_test)} samples")
    print(f"\nTarget distribution (train):")
    print(y_train.value_counts().sort_index())
    
    # Scale features
    print("\n5️⃣ SCALING FEATURES")
    print("-" * 70)
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    
    # Train models
    print("\n6️⃣ TRAINING MODELS")
    print("-" * 70)
    
    results = []
    
    # Random Forest
    print("\n  1. RandomForestClassifier...")
    try:
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        rf.fit(X_train_scaled, y_train)
        preds_rf = rf.predict(X_test_scaled)
        acc_rf, f1_rf, mae_rf, rmse_rf = evaluate_clf(y_test, preds_rf)
        print(f"     ✓ Acc={acc_rf:.4f} | F1={f1_rf:.4f} | MAE={mae_rf:.4f}")
        results.append(("RandomForest", rf, acc_rf, preds_rf))
    except Exception as e:
        print(f"     ✗ Failed: {e}")
    
    # Gradient Boosting
    print("\n  2. GradientBoostingClassifier...")
    try:
        gb = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=8,
            min_samples_split=5,
            min_samples_leaf=2,
            subsample=0.9,
            random_state=42
        )
        gb.fit(X_train_scaled, y_train)
        preds_gb = gb.predict(X_test_scaled)
        acc_gb, f1_gb, mae_gb, rmse_gb = evaluate_clf(y_test, preds_gb)
        print(f"     ✓ Acc={acc_gb:.4f} | F1={f1_gb:.4f} | MAE={mae_gb:.4f}")
        results.append(("GradientBoosting", gb, acc_gb, preds_gb))
    except Exception as e:
        print(f"     ✗ Failed: {e}")
    
    # XGBoost
    print("\n  3. XGBClassifier...")
    try:
        xgb = XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=8,
            subsample=0.9,
            random_state=42,
            verbosity=0
        )
        xgb.fit(X_train_scaled, y_train)
        preds_xgb = xgb.predict(X_test_scaled)
        acc_xgb, f1_xgb, mae_xgb, rmse_xgb = evaluate_clf(y_test, preds_xgb)
        print(f"     ✓ Acc={acc_xgb:.4f} | F1={f1_xgb:.4f} | MAE={mae_xgb:.4f}")
        results.append(("XGBoost", xgb, acc_xgb, preds_xgb))
    except Exception as e:
        print(f"     ✗ Failed: {e}")
    
    # Select best model
    if not results:
        print("❌ No models trained successfully")
        return
    
    results.sort(key=lambda x: x[2], reverse=True)
    best_name, best_model, best_acc, best_preds = results[0]
    
    print(f"\n{'='*70}")
    print(f"✅ BEST MODEL: {best_name} (Accuracy={best_acc:.4f})")
    print(f"{'='*70}")
    
    # Final evaluation
    print("\n7️⃣ FINAL TEST RESULTS")
    print("-" * 70)
    acc, f1, mae, rmse = evaluate_clf(y_test, best_preds)
    print(f"Accuracy:  {acc:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"MAE:       {mae:.4f}")
    print(f"RMSE:      {rmse:.4f}")
    
    # Save model
    print("\n8️⃣ SAVING MODEL")
    print("-" * 70)
    joblib.dump({
        "model": best_model,
        "scaler": scaler,
        "features": X_train.columns.tolist(),
        "model_name": best_name
    }, "model.pkl")
    print("✓ Model saved to model.pkl")

if __name__ == "__main__":
    main()