"""
Compute ETA (Estimated Time of Arrival) targets for the dual-task pipeline.

For each AIS record, computes the time remaining (in minutes) until the vessel
reaches its destination port. This provides a meaningful regression target.
"""
import argparse
import pandas as pd
import numpy as np
from pathlib import Path


def compute_eta_target(df: pd.DataFrame) -> pd.Series:
    """
    Compute ETA in minutes for each record.
    
    Strategy:
    - Group by vessel (mmsi) and destination (port_label)
    - For each group, find the last timestamp (arrival time)
    - Compute time difference from current timestamp to arrival
    - Return as minutes
    
    Args:
        df: DataFrame with 'timestamp', 'mmsi', and 'port_label' columns
        
    Returns:
        Series of ETA values in minutes
    """
    df = df.copy()
    
    # Ensure timestamp is datetime
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    else:
        # Fallback: use placeholder
        return pd.Series(np.zeros(len(df)), index=df.index)
    
    # If no port_label, use a single group
    if "port_label" not in df.columns:
        df["port_label"] = "UNKNOWN"
    
    # If no mmsi, use index as vessel ID
    if "mmsi" not in df.columns:
        df["mmsi"] = df.index
    
    eta_minutes = []
    
    # Group by vessel and destination
    grouped = df.groupby(["mmsi", "port_label"], sort=False)
    
    for (mmsi, port), group in grouped:
        # Sort by timestamp
        group = group.sort_values("timestamp")
        
        # Last timestamp is arrival time for this trajectory segment
        arrival_time = group["timestamp"].max()
        
        # Compute time remaining for each record
        time_remaining = (arrival_time - group["timestamp"]).dt.total_seconds() / 60.0
        
        # Handle negative values (shouldn't happen but be safe)
        time_remaining = time_remaining.clip(lower=0)
        
        eta_minutes.extend(time_remaining.tolist())
    
    # Create series with original index
    result = pd.Series(eta_minutes, index=df.index)
    
    return result


def main():
    ap = argparse.ArgumentParser(description="Compute ETA targets for AIS data")
    ap.add_argument("--input", required=True, help="Input Parquet file (clean or feat)")
    ap.add_argument("--output", required=True, help="Output Parquet file with eta_minutes column")
    args = ap.parse_args()
    
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")
    
    print(f"Loading data from {args.input}...")
    df = pd.read_parquet(input_path)
    print(f"Loaded {len(df)} rows")
    
    print("Computing ETA targets...")
    df["eta_minutes"] = compute_eta_target(df)
    
    print(f"ETA statistics:")
    print(f"  Mean: {df['eta_minutes'].mean():.2f} minutes")
    print(f"  Median: {df['eta_minutes'].median():.2f} minutes")
    print(f"  Max: {df['eta_minutes'].max():.2f} minutes")
    print(f"  Min: {df['eta_minutes'].min():.2f} minutes")
    
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_parquet(out_path, index=False)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
