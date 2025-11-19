import pandas as pd
import numpy as np

def rename_columns(df):
    """Rename CSV columns to standard names."""
    return df.rename(columns={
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
    }, errors='ignore')

def parse_timestamps(df):
    """Parse timestamp column - auto-detects column name."""
    df = df.copy()
    
    # Possible timestamp column names
    possible_cols = ['timestamp', 'Timestamp', 'time', 'date', 'datetime', 
                     'created_at', 'collected_at', 'Time', 'Date']
    
    for col in possible_cols:
        if col in df.columns:
            try:
                df['timestamp'] = pd.to_datetime(df[col], format='%d-%m-%Y %H:%M', errors='coerce')
                print(f"✓ Parsed '{col}' as timestamp")
                return df
            except Exception as e:
                print(f"Warning: Could not parse '{col}': {e}")
    
    raise ValueError(
        f"❌ No timestamp column found!\n"
        f"Expected one of: {possible_cols}\n"
        f"Available columns: {df.columns.tolist()}"
    )

def create_lags(df, lags=24):
    """Create lag features."""
    df = df.copy()
    if 'cpu_usage' in df.columns:
        for lag in range(1, lags + 1):
            df[f'cpu_lag_{lag}'] = df['cpu_usage'].shift(lag)
    if 'requests_per_second' in df.columns:
        for lag in range(1, lags + 1):
            df[f'requests_lag_{lag}'] = df['requests_per_second'].shift(lag)
    return df