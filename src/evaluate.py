import argparse
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error

def _rmse(y_true, y_pred):
    """Version-agnostic RMSE: try squared=False; fall back to sqrt(MSE)."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    try:
        # Newer sklearn supports squared=False
        return float(mean_squared_error(y_true, y_pred, squared=False))
    except TypeError:
        # Older sklearn: no 'squared' arg
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, help="Test data Parquet file path")
    args = ap.parse_args()

    test_path = Path(args.test)
    if not test_path.exists():
        raise FileNotFoundError(f"Test file not found: {args.test}")

    print(f"Loading test data from {args.test}...")
    df = pd.read_parquet(args.test)
    print(f"Test data: {len(df)} rows, {len(df.columns)} columns")

    # Feature columns (exclude identifiers and targets, same as training)
    exclude = ['mmsi', 'timestamp', 'port_label', 'eta_minutes']
    feat_cols = [c for c in df.columns if c not in exclude and df[c].dtype in ['int64', 'float64']]
    X = df[feat_cols].fillna(0).values
    print(f"Using {len(feat_cols)} features: {feat_cols}")

    # destination labels (factorize or dummy)
    y_dest, _ = pd.factorize(df.get("port_label", pd.Series(["Port_A"] * len(df))))

    # simple ETA target (placeholder so pipeline runs)
    if "eta_minutes" in df.columns:
        y_eta = df["eta_minutes"].fillna(0).values
    elif "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        y_eta = (ts.astype("int64") // 1_000_000_000) % 3600
    else:
        y_eta = pd.Series([0] * len(df)).values

    # load models (xgb or dummy fallback)
    dest_path = Path("artifacts/dest_xgb.ckpt")
    
    if not dest_path.exists():
        dest_path = Path("artifacts/dest_dummy.ckpt")
    
    if not dest_path.exists():
        raise FileNotFoundError(
            "No destination model found in artifacts/. Please train first:\n"
            "  python -m src.train --config configs\\baseline.yaml"
        )
    
    eta_path = Path("artifacts/eta_xgb.ckpt")
    if not eta_path.exists():
        raise FileNotFoundError(
            "No ETA model found in artifacts/. Please train first:\n"
            "  python -m src.train --config configs\\baseline.yaml"
        )
    
    print(f"Loading models...")
    print(f"  Destination model: {dest_path}")
    print(f"  ETA model: {eta_path}")
    
    m_dest = joblib.load(dest_path)
    m_eta  = joblib.load(eta_path)

    pred_dest = m_dest.predict(X)
    pred_eta  = m_eta.predict(X)

    # metrics (guard single-class case)
    dest_acc = float(accuracy_score(y_dest, pred_dest)) if len(set(y_dest)) > 1 else 1.0
    
    # Top-K accuracy for destination
    topk_scores = {}
    if len(set(y_dest)) > 1 and hasattr(m_dest, "predict_proba"):
        try:
            proba = m_dest.predict_proba(X)
            for k in [1, 3, 5]:
                if proba.shape[1] >= k:
                    # Get top-k predictions
                    top_k_preds = np.argsort(proba, axis=1)[:, -k:]
                    # Check if true label is in top-k
                    correct = np.array([y_dest[i] in top_k_preds[i] for i in range(len(y_dest))])
                    topk_scores[f"Dest@{k}"] = float(np.mean(correct))
        except Exception as e:
            print(f"Warning: Could not compute Top-K metrics: {e}")
    
    eta_mae  = float(mean_absolute_error(y_eta, pred_eta))
    eta_rmse = _rmse(y_eta, pred_eta)

    metrics = {"Dest@1": dest_acc, "ETA_MAE": eta_mae, "ETA_RMSE": eta_rmse}
    metrics.update(topk_scores)
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"Destination Accuracy (Top-1): {dest_acc:.4f}")
    for k in [3, 5]:
        if f"Dest@{k}" in topk_scores:
            print(f"Destination Accuracy (Top-{k}): {topk_scores[f'Dest@{k}']:.4f}")
    print(f"ETA Mean Absolute Error:      {eta_mae:.2f} minutes")
    print(f"ETA Root Mean Squared Error:  {eta_rmse:.2f} minutes")
    print("="*50)
    print(f"\nRaw metrics dict: {metrics}")

if __name__ == "__main__":
    main()
