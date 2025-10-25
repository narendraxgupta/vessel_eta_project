# src/error_analysis.py
"""
Analyze prediction errors across voyage phases (departure/enroute/arrival).
Usage: python -m src.error_analysis --model artifacts/dest_xgb.ckpt --data data/feat.parquet
"""
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from sklearn.metrics import accuracy_score, mean_absolute_error

def compute_voyage_phase(df):
    """
    Estimate voyage phase based on distance traveled and time elapsed.
    
    Phases:
    - departure: first 20% of trajectory
    - enroute: middle 60%
    - arrival: last 20%
    
    Returns dataframe with 'phase' column
    """
    print("Computing voyage phases...")
    
    df = df.copy()
    df['phase'] = 'enroute'  # default
    
    # Group by vessel
    if 'mmsi' not in df.columns:
        print("Warning: No mmsi column, cannot compute phases")
        return df
    
    for mmsi, group in df.groupby('mmsi'):
        indices = group.index
        n = len(indices)
        
        if n < 5:
            continue
        
        # Define phase boundaries
        departure_end = int(0.2 * n)
        arrival_start = int(0.8 * n)
        
        # Assign phases
        df.loc[indices[:departure_end], 'phase'] = 'departure'
        df.loc[indices[arrival_start:], 'phase'] = 'arrival'
    
    print(f"Phase distribution:")
    print(df['phase'].value_counts())
    
    return df

def analyze_errors_by_phase(df, y_true_dest, y_pred_dest, y_true_eta, y_pred_eta):
    """
    Compute metrics broken down by voyage phase.
    
    Args:
        df: DataFrame with 'phase' column
        y_true_dest, y_pred_dest: True and predicted destinations
        y_true_eta, y_pred_eta: True and predicted ETAs
    
    Returns:
        Dictionary with metrics per phase
    """
    print("\nAnalyzing errors by phase...")
    
    results = {}
    
    for phase in ['departure', 'enroute', 'arrival']:
        mask = df['phase'] == phase
        
        if mask.sum() == 0:
            print(f"No samples for phase: {phase}")
            continue
        
        # Destination accuracy
        acc = accuracy_score(y_true_dest[mask], y_pred_dest[mask])
        
        # ETA MAE
        mae = mean_absolute_error(y_true_eta[mask], y_pred_eta[mask])
        
        results[phase] = {
            'count': mask.sum(),
            'dest_accuracy': acc,
            'eta_mae': mae
        }
        
        print(f"{phase:10s}: n={mask.sum():5d}, Dest Acc={acc:.3f}, ETA MAE={mae:.2f} min")
    
    return results

def plot_error_by_phase(results, output_path='artifacts/error_by_phase.png'):
    """
    Create bar plot showing errors across voyage phases.
    
    Args:
        results: Dict from analyze_errors_by_phase
        output_path: Where to save plot
    """
    print(f"\nCreating error plot...")
    
    phases = list(results.keys())
    dest_acc = [results[p]['dest_accuracy'] for p in phases]
    eta_mae = [results[p]['eta_mae'] for p in phases]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Destination accuracy
    ax1.bar(phases, dest_acc, color='steelblue', alpha=0.8)
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Destination Prediction Accuracy by Phase')
    ax1.set_ylim([0, 1])
    ax1.grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(dest_acc):
        ax1.text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=10)
    
    # ETA MAE
    ax2.bar(phases, eta_mae, color='coral', alpha=0.8)
    ax2.set_ylabel('Mean Absolute Error (minutes)')
    ax2.set_title('ETA Prediction Error by Phase')
    ax2.grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(eta_mae):
        ax2.text(i, v + max(eta_mae)*0.02, f'{v:.1f}', ha='center', fontsize=10)
    
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved plot to {output_path}")
    plt.close()

def plot_eta_error_distribution(y_true, y_pred, phase_labels, output_path='artifacts/eta_error_dist.png'):
    """
    Plot distribution of ETA errors by phase.
    
    Args:
        y_true, y_pred: True and predicted ETA
        phase_labels: Phase label for each sample
        output_path: Where to save plot
    """
    print("Creating ETA error distribution plot...")
    
    errors = y_pred - y_true
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    
    for i, phase in enumerate(['departure', 'enroute', 'arrival']):
        mask = phase_labels == phase
        
        if mask.sum() == 0:
            continue
        
        phase_errors = errors[mask]
        
        axes[i].hist(phase_errors, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
        axes[i].axvline(0, color='red', linestyle='--', linewidth=2, label='Perfect prediction')
        axes[i].set_xlabel('Prediction Error (minutes)')
        axes[i].set_title(f'{phase.capitalize()} Phase\nMAE={np.abs(phase_errors).mean():.2f} min')
        axes[i].grid(axis='y', alpha=0.3)
        axes[i].legend()
    
    axes[0].set_ylabel('Frequency')
    fig.suptitle('ETA Prediction Error Distribution by Voyage Phase', fontsize=14, y=1.02)
    
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved plot to {output_path}")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Analyze prediction errors by voyage phase')
    parser.add_argument('--dest_model', default='artifacts/dest_xgb.ckpt', help='Destination model')
    parser.add_argument('--eta_model', default='artifacts/eta_xgb.ckpt', help='ETA model')
    parser.add_argument('--data', default='data/feat.parquet', help='Feature data')
    parser.add_argument('--output_dir', default='artifacts', help='Output directory for plots')
    args = parser.parse_args()
    
    print("=" * 60)
    print("Error Analysis by Voyage Phase")
    print("=" * 60)
    
    # Load data
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Data file not found: {data_path}")
        return
    
    print(f"Loading data from {data_path}...")
    df = pd.read_parquet(data_path)
    print(f"Loaded {len(df)} samples")
    
    # Prepare features - match training data
    # Load to check what features were used during training
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    # Remove non-feature columns
    exclude = ['mmsi', 'timestamp', 'port_label', 'eta_minutes']
    feat_cols = [c for c in numeric_cols if c not in exclude]
    X = df[feat_cols].fillna(0).values
    
    print(f"Using {len(feat_cols)} features: {feat_cols}")
    print(f"Feature matrix shape: {X.shape}")
    
    # Load models
    print(f"\nLoading models...")
    try:
        dest_model = joblib.load(args.dest_model)
        eta_model = joblib.load(args.eta_model)
        print("✓ Models loaded successfully")
    except Exception as e:
        print(f"Error loading models: {e}")
        return
    
    # Get predictions
    print("Generating predictions...")
    y_pred_dest = dest_model.predict(X)
    y_pred_eta = eta_model.predict(X)
    
    # Get true labels
    if 'port_label' in df.columns:
        # Need to encode port_label same as training
        y_true_dest, _ = pd.factorize(df['port_label'].astype(str))
    else:
        print("Warning: No port_label column, skipping destination analysis")
        y_true_dest = np.zeros(len(df))
    
    if 'eta_minutes' in df.columns:
        y_true_eta = df['eta_minutes'].fillna(0).values
    else:
        print("Warning: No eta_minutes column, using placeholder")
        y_true_eta = np.zeros(len(df))
    
    # Compute phases
    df = compute_voyage_phase(df)
    
    # Analyze
    results = analyze_errors_by_phase(df, y_true_dest, y_pred_dest, y_true_eta, y_pred_eta)
    
    # Plot
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plot_error_by_phase(results, output_dir / 'error_by_phase.png')
    plot_eta_error_distribution(y_true_eta, y_pred_eta, df['phase'].values, 
                                 output_dir / 'eta_error_dist.png')
    
    print("\n✓ Error analysis complete!")

if __name__ == '__main__':
    main()
