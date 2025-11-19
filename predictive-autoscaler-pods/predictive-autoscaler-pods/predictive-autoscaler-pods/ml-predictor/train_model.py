# ml_predictor/train_model.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
import joblib
import os
import math

# Load dataset WITHOUT parsing dates yet
data_path = os.path.join("data", "metrics.csv")
print(f"Loading data from: {data_path}")

data = pd.read_csv(data_path)

# RENAME COLUMNS to match expected names
print("\nOriginal columns:", data.columns.tolist())

data = data.rename(columns={
    'Timestamp': 'timestamp',
    'CPU': 'cpu_usage',
    'PackRecv': 'requests_per_second',
    'PodsNumber': 'replicas',
    'Duration': 'duration',
    'InitialPodsNumber': 'initial_pods',
    'StressUpRate': 'stress_rate',
    'Experiment': 'experiment',
    'Type': 'type',
    'CPUThreshold': 'cpu_threshold'
})

# Parse timestamp AFTER renaming (don't specify column in read_csv)
try:
    data['timestamp'] = pd.to_datetime(data['timestamp'], format='%d-%b-%Y %H:%M:%S')
except Exception as e:
    print(f"Warning: Could not parse timestamp with format: {e}")
    data['timestamp'] = pd.to_datetime(data['timestamp'])

data = data.sort_values('timestamp').reset_index(drop=True)

print("Renamed columns:", data.columns.tolist())
print(f"Data shape: {data.shape}")
print(f"\nFirst few rows:")
print(data.head())
print(f"\nData types:")
print(data.dtypes)

# ===== FEATURE ENGINEERING =====
print("\n" + "="*60)
print("FEATURE ENGINEERING")
print("="*60)

df = data.copy()
cols = ['cpu_usage', 'requests_per_second']

# Time features
df['hour'] = df['timestamp'].dt.hour
df['dow'] = df['timestamp'].dt.dayofweek
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

# Lag features (deep lags)
for c in cols:
    for lag in range(1, 13):
        df[f'{c}_lag{lag}'] = df[c].shift(lag)

# Rolling statistics
for c in cols:
    for w in [3, 5, 7]:
        s = df[c].shift(1)
        df[f'{c}_roll_mean_{w}'] = s.rolling(w, min_periods=1).mean()
        df[f'{c}_roll_std_{w}'] = s.rolling(w, min_periods=1).std().fillna(0)

# EWM
for c in cols:
    for span in [6, 12]:
        df[f'{c}_ewm_{span}'] = df[c].shift(1).ewm(span=span, adjust=False).mean()

# Diffs
for c in cols:
    df[f'{c}_diff1'] = df[c].diff(1).fillna(0)

# Lagged replicas (strong signal)
for lag in range(1, 6):
    df[f'replicas_lag{lag}'] = df['replicas'].shift(lag)

# Load score
df['load_score'] = (0.7 * (df['cpu_usage'] / (df['cpu_usage'].max() + 1e-6)) + 
                    0.3 * (df['requests_per_second'] / (df['requests_per_second'].max() + 1e-6)))

# Drop NaNs
df = df.dropna().reset_index(drop=True)
print(f"After feature engineering: {df.shape[1]} features, {len(df)} rows")

# ===== PREPARE DATA =====
print("\n" + "="*60)
print("PREPARING DATA")
print("="*60)

X = df.drop(['timestamp', 'replicas', 'duration', 'initial_pods', 'stress_rate', 
             'experiment', 'type', 'cpu_threshold'], axis=1, errors='ignore')
y = df['replicas'].astype(int)

# Time-series split (NO SHUFFLE)
n = len(X)
train_size = int(n * 0.70)
test_size = n - train_size

X_train = X.iloc[:train_size].reset_index(drop=True)
X_test = X.iloc[train_size:].reset_index(drop=True)
y_train = y.iloc[:train_size].reset_index(drop=True)
y_test = y.iloc[train_size:].reset_index(drop=True)

print(f"Train: {len(X_train)} | Test: {len(X_test)}")
print(f"Target distribution (train):\n{pd.Series(y_train).value_counts().sort_index()}")

# Scale
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

# ===== TRAIN MODELS =====
print("\n" + "="*60)
print("TRAINING MODELS")
print("="*60)

results = []

# 1. Random Forest
print("\n1. RandomForestClassifier...")
try:
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )
    rf.fit(X_train_scaled, y_train)
    preds = rf.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average='weighted', zero_division=0)
    mae = mean_absolute_error(y_test, preds)
    rmse = math.sqrt(mean_squared_error(y_test, preds))
    print(f"   RF: Acc={acc:.4f} F1={f1:.4f} MAE={mae:.4f}")
    results.append(("RF", rf, acc))
except Exception as e:
    print(f"   Failed: {e}")

# 2. Gradient Boosting
print("\n2. GradientBoostingClassifier...")
try:
    gb = GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=8,
        min_samples_split=4,
        min_samples_leaf=2,
        subsample=0.9,
        random_state=42
    )
    gb.fit(X_train_scaled, y_train)
    preds = gb.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average='weighted', zero_division=0)
    mae = mean_absolute_error(y_test, preds)
    rmse = math.sqrt(mean_squared_error(y_test, preds))
    print(f"   GB: Acc={acc:.4f} F1={f1:.4f} MAE={mae:.4f}")
    results.append(("GB", gb, acc))
except Exception as e:
    print(f"   Failed: {e}")

# Pick best
if results:
    results.sort(key=lambda x: x[2], reverse=True)
    best_name, best_model, best_acc = results[0]
    print(f"\n✓ Best: {best_name} (Acc={best_acc:.4f})")
else:
    print("No models trained!")
    exit(1)

# ===== FINAL RESULTS =====
print("\n" + "="*60)
print("FINAL TEST RESULTS")
print("="*60)
preds = best_model.predict(X_test_scaled)
acc = accuracy_score(y_test, preds)
f1 = f1_score(y_test, preds, average='weighted', zero_division=0)
mae = mean_absolute_error(y_test, preds)
rmse = math.sqrt(mean_squared_error(y_test, preds))

print(f"Model: {best_name}")
print(f"Accuracy:  {acc:.4f}")
print(f"F1-Score:  {f1:.4f}")
print(f"MAE:       {mae:.4f}")
print(f"RMSE:      {rmse:.4f}")

# Save
os.makedirs(".", exist_ok=True)
joblib.dump({
    "model": best_model,
    "scaler": scaler,
    "features": X_train.columns.tolist(),
    "model_name": best_name
}, "model.pkl")
print("\n✓ Model saved to model.pkl")
