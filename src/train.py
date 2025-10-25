# src/train.py
import argparse, yaml, pandas as pd, numpy as np, joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from .models import ModelSpec, build_model

def _fit_xgb_with_es(model, Xtr, ytr, Xva, yva, rounds=40, is_classifier=True):
    """
    Try early stopping via keyword first; if unsupported, try callbacks;
    if still unsupported, fit without ES. Compatible with many XGBoost versions.
    """
    # 1) Try keyword argument (newer wrappers)
    try:
        model.fit(
            Xtr, ytr,
            eval_set=[(Xva, yva)],
            early_stopping_rounds=rounds,
            verbose=False,
        )
        return model
    except TypeError:
        pass
    # 2) Try callbacks (works broadly)
    try:
        from xgboost.callback import EarlyStopping
        model.fit(
            Xtr, ytr,
            eval_set=[(Xva, yva)],
            callbacks=[EarlyStopping(rounds=rounds, save_best=True)],
            verbose=False,
        )
        return model
    except Exception:
        pass
    # 3) Fall back: no ES
    model.fit(Xtr, ytr)
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="YAML config file path")
    ap.add_argument("--max_rows", type=int, default=80000, help="Limit rows for faster training (0 = all)")
    ap.add_argument("--top_labels", type=int, default=50, help="Keep top-K frequent labels; others -> OTHER")
    ap.add_argument("--model", default="xgb", choices=["logreg", "xgb", "svm", "rf", "lgbm", "catboost"], 
                    help="Model type: logreg, xgb, svm, rf, lgbm, catboost")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Config is optional
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Warning: Config file not found: {args.config}, continuing with defaults")
    else:
        try:
            _ = yaml.safe_load(open(args.config, "r"))
        except Exception as e:
            print(f"Warning: Could not parse config file: {e}, continuing with defaults")

    # Check if feature file exists
    feat_path = Path("data/feat.parquet")
    if not feat_path.exists():
        raise FileNotFoundError(
            "data/feat.parquet not found. Please run:\n"
            "  python -m src.data_prep --input demo_data\\sample_ais.csv --output data\\clean.parquet\n"
            "  python -m src.features  --input data\\clean.parquet        --output data\\feat.parquet"
        )

    print(f"Loading data from {feat_path}...")
    df = pd.read_parquet(feat_path)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    
    if args.max_rows and args.max_rows > 0 and len(df) > args.max_rows:
        df = df.sample(n=args.max_rows, random_state=args.seed).reset_index(drop=True)
        print(f"Sampled down to {len(df)} rows")
    
    if df.empty:
        raise ValueError("data/feat.parquet is empty.")

    # Numeric features only, excluding metadata and targets
    numeric_df = df.select_dtypes(include=["number"])
    exclude_cols = ['mmsi', 'eta_minutes']  # These are metadata/target, not features
    feat_cols = [c for c in numeric_df.columns if c not in exclude_cols]
    X = numeric_df[feat_cols].fillna(0).values
    print(f"Numeric features: {len(feat_cols)} columns")
    print(f"Feature columns: {feat_cols}")
    
    if len(feat_cols) == 0:
        raise ValueError("No numeric features found in the dataset.")

    # ===== Destination labels =====
    if "port_label" in df.columns:
        labels_series = df["port_label"].astype(str)
        if args.top_labels and args.top_labels > 0:
            vc = labels_series.value_counts()
            keep = set(vc.head(args.top_labels).index)
            labels_series = labels_series.where(labels_series.isin(keep), other="OTHER")
        y_dest, labels_idx = pd.factorize(labels_series)
        labels = list(labels_idx.astype(str))
    else:
        y_dest = np.zeros(len(df), dtype=int)
        labels = ["UNK"]

    n_classes = int(len(set(y_dest)))
    print(f"Number of destination classes: {n_classes}")
    Path("artifacts").mkdir(exist_ok=True)

    # ===== Destination model =====
    if n_classes < 2:
        print("Warning: Only 1 class found. Using DummyClassifier.")
        m_dest = DummyClassifier(strategy="most_frequent").fit(X, y_dest)
        dest_ckpt = "artifacts/dest_dummy.ckpt"
    else:
        print(f"Training destination classifier ({args.model}) with {n_classes} classes...")
        Xtr, Xva, ytr, yva = train_test_split(
            X, y_dest, test_size=0.2, random_state=args.seed, stratify=y_dest
        )
        print(f"Train set: {len(Xtr)} samples, Validation set: {len(Xva)} samples")
        
        # Build model using model factory
        dest_spec = ModelSpec(task='dest', kind=args.model)
        m_dest = build_model(dest_spec)
        m_dest.fit(Xtr, ytr)
        
        # Evaluate
        acc_tr = m_dest.score(Xtr, ytr)
        acc_va = m_dest.score(Xva, yva)
        print(f"Train accuracy: {acc_tr:.4f}, Validation accuracy: {acc_va:.4f}")
        dest_ckpt = f"artifacts/dest_{args.model}.ckpt"

    # ===== ETA regressor target =====
    print("\nPreparing ETA regression target...")
    if "eta_minutes" in df.columns:
        # Use computed ETA target if available
        y_eta = df["eta_minutes"].fillna(0).values
        print(f"Using eta_minutes column (mean: {np.mean(y_eta):.2f} min)")
    elif "timestamp" in df.columns:
        # Fallback: compute simple time-based target
        ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        y_eta = (ts.astype("int64") // 1_000_000_000) % 3600
        print("Warning: Using placeholder ETA target. Run compute_eta.py for real target.")
    else:
        y_eta = np.zeros(len(df), dtype=float)
        print("Warning: No timestamp column. Using zero ETA target.")

    Xtr_e, Xva_e, ytr_e, yva_e = train_test_split(X, y_eta, test_size=0.2, random_state=args.seed)
    print(f"ETA Train set: {len(Xtr_e)} samples, Validation set: {len(Xva_e)} samples")

    print(f"Training ETA regressor ({args.model})...")
    eta_spec = ModelSpec(task='eta', kind=args.model)
    m_eta = build_model(eta_spec)
    m_eta.fit(Xtr_e, ytr_e)
    
    # Evaluate
    r2_tr = m_eta.score(Xtr_e, ytr_e)
    r2_va = m_eta.score(Xva_e, yva_e)
    print(f"Train R²: {r2_tr:.4f}, Validation R²: {r2_va:.4f}")
    print("ETA regressor training complete!")

    # ===== Save =====
    print("\nSaving models...")
    joblib.dump(m_dest, dest_ckpt)
    joblib.dump(m_eta,  f"artifacts/eta_{args.model}.ckpt")
    joblib.dump({"labels": labels}, "artifacts/dest_labels.pkl")
    print(f"✓ Saved: {dest_ckpt}, artifacts/eta_{args.model}.ckpt, artifacts/dest_labels.pkl")
    print(f"✓ Total destination labels: {len(labels)}")

if __name__ == "__main__":
    main()
