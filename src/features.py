import argparse, pandas as pd
from pathlib import Path

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("Input dataframe is empty. Cannot add features.")
    
    if "timestamp" in df.columns:
        sort_cols = [c for c in ["mmsi", "timestamp"] if c in df.columns]
        df = df.sort_values(sort_cols).copy()
    else:
        df = df.copy()

    for col in ["sog", "cog", "lat", "lon"]:
        if col in df.columns:
            if "mmsi" in df.columns:
                df[f"d_{col}"] = df.groupby("mmsi")[col].diff().fillna(0.0)
            else:
                df[f"d_{col}"] = df[col].diff().fillna(0.0)

    if "sog" in df.columns:
        df["acc"] = (
            df.groupby("mmsi")["sog"].diff().fillna(0.0)
            if "mmsi" in df.columns
            else df["sog"].diff().fillna(0.0)
        )
    
    # Turn rate from COG changes (degrees per time unit)
    if "cog" in df.columns and "timestamp" in df.columns:
        df["timestamp_dt"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        
        if "mmsi" in df.columns:
            # Time delta in seconds
            df["time_diff"] = df.groupby("mmsi")["timestamp_dt"].diff().dt.total_seconds()
            # COG delta (handling wraparound at 0/360)
            cog_diff = df.groupby("mmsi")["cog"].diff()
            # Normalize to [-180, 180]
            cog_diff = ((cog_diff + 180) % 360) - 180
            # Turn rate in degrees/second
            df["turn_rate"] = cog_diff / df["time_diff"].replace(0, 1)
        else:
            df["time_diff"] = df["timestamp_dt"].diff().dt.total_seconds()
            cog_diff = df["cog"].diff()
            cog_diff = ((cog_diff + 180) % 360) - 180
            df["turn_rate"] = cog_diff / df["time_diff"].replace(0, 1)
        
        df["turn_rate"] = df["turn_rate"].fillna(0.0)
        df.drop(columns=["time_diff", "timestamp_dt"], inplace=True, errors="ignore")
    
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input Parquet file path")
    ap.add_argument("--output", required=True, help="Output Parquet file path")
    args = ap.parse_args()
    
    # Validate input file exists
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")
    
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Reading data from {args.input}...")
    df = pd.read_parquet(args.input)
    print(f"Initial rows: {len(df)}, columns: {len(df.columns)}")
    
    df = add_features(df)
    print(f"After feature engineering: {len(df)} rows, {len(df.columns)} columns")
    
    df.to_parquet(out, index=False)
    print(f"Saved to {out}")

if __name__ == "__main__":
    main()
