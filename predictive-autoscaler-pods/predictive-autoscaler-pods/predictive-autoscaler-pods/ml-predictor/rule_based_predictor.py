import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = Path(__file__).parent / "data" / "metrics.csv"

def analyze_correlations():
    """Check if metrics correlate with replicas at all."""
    df = pd.read_csv(DATA_PATH, parse_dates=['timestamp'])
    
    print("=" * 70)
    print("DATA QUALITY ANALYSIS")
    print("=" * 70)
    
    # 1. Check correlations
    print("\n1. CORRELATION WITH REPLICAS:")
    print("-" * 70)
    corr = df[['cpu_usage', 'memory_usage', 'requests_per_second', 'replicas']].corr()['replicas'].sort_values(ascending=False)
    print(corr)
    
    if corr[1:].abs().max() < 0.2:
        print("\n❌ CRITICAL: Metrics have near-zero correlation with replicas!")
        print("   This explains the low accuracy. Your metrics don't drive scaling.")
    
    # 2. Check autocorrelation (replicas with lagged replicas)
    print("\n\n2. REPLICA AUTOCORRELATION (lag-1):")
    print("-" * 70)
    replicas_lag1 = df['replicas'].shift(1)
    autocorr = df['replicas'].corr(replicas_lag1)
    print(f"Replica(t) vs Replica(t-1): {autocorr:.4f}")
    
    if autocorr > 0.7:
        print("✓ Strong autocorrelation - replicas are sticky (good signal for prediction)")
    elif autocorr > 0.3:
        print("⚠ Moderate autocorrelation")
    else:
        print("❌ Weak autocorrelation - replicas change frequently (no pattern)")
    
    # 3. Replica distribution
    print("\n\n3. REPLICA DISTRIBUTION:")
    print("-" * 70)
    print(df['replicas'].value_counts().sort_index())
    print(f"\nMean replicas: {df['replicas'].mean():.2f}")
    print(f"Std replicas: {df['replicas'].std():.2f}")
    
    # 4. Metric statistics
    print("\n\n4. METRIC STATISTICS:")
    print("-" * 70)
    print(df[['cpu_usage', 'memory_usage', 'requests_per_second']].describe())
    
    # 5. Check for data collection issues
    print("\n\n5. DATA COLLECTION ISSUES:")
    print("-" * 70)
    print(f"Total rows: {len(df)}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"Duplicates: {df.duplicated().sum()}")
    
    # Check if metrics are constant
    for col in ['cpu_usage', 'memory_usage', 'requests_per_second']:
        if df[col].std() < 0.01:
            print(f"❌ {col} is nearly constant (std={df[col].std():.6f})")
    
    # 6. Time series plot insights
    print("\n\n6. TIME SERIES INSIGHTS:")
    print("-" * 70)
    print("Replica changes per hour:")
    df['hour'] = df['timestamp'].dt.floor('H')
    hourly = df.groupby('hour')['replicas'].agg(['min', 'max', 'std', 'count'])
    print(hourly.head(10))
    
    print("\n" + "=" * 70)
    print("DIAGNOSIS COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    analyze_correlations()