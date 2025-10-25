import argparse
from pathlib import Path
import pandas as pd

def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    subset = [c for c in ["mmsi", "timestamp"] if c in df.columns]
    df = (df.drop_duplicates(subset=subset, keep="first")
            if subset else df.drop_duplicates(keep="first")).copy()

    if "timestamp" in df.columns:
        df = df.assign(timestamp=pd.to_datetime(df["timestamp"], utc=True, errors="coerce"))
        sort_cols = [c for c in ["mmsi", "timestamp"] if c in df.columns]
        if sort_cols:
            df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    if "sog" in df.columns:
        df = df.loc[df["sog"].between(0, 60)]

    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input CSV file path")
    ap.add_argument("--output", required=True, help="Output Parquet file path")
    args = ap.parse_args()

    # Validate input file exists
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")
    
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    
    # Read and clean data
    print(f"Reading data from {args.input}...")
    df = pd.read_csv(args.input, low_memory=False)
    print(f"Initial rows: {len(df)}")
    
    df = clean(df)
    print(f"After cleaning: {len(df)} rows")
    
    if df.empty:
        raise ValueError("Cleaned dataframe is empty. Check your input data.")
    
    df.to_parquet(out, index=False)
    print(f"Saved to {out}")

if __name__ == "__main__":
    main()
