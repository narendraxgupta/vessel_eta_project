# src/weather_ablation.py
"""
Framework for weather/sea-state ablation experiments.
This demonstrates the structure - actual weather data integration is left for future work.

Usage: python -m src.weather_ablation --config configs/baseline.yaml --mode ablation
"""
import argparse
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error

# Placeholder weather features
WEATHER_FEATURES = [
    'wind_speed',        # knots
    'wave_height',       # meters
    'sea_state',         # Beaufort scale 0-12
    'visibility',        # nautical miles
    'precipitation',     # mm/hr
    'air_temp',          # celsius
    'sea_temp',          # celsius
    'current_speed',     # knots
    'current_direction'  # degrees
]

def generate_synthetic_weather(df):
    """
    Generate synthetic weather features for demonstration purposes.
    
    In production, these would be fetched from:
    - NOAA GFS weather models
    - OpenWeather Marine API
    - Copernicus Marine Service
    - Vessel's own sensor data
    
    Args:
        df: DataFrame with lat, lon, timestamp columns
    
    Returns:
        DataFrame with added weather columns
    """
    print("Generating synthetic weather features...")
    print("NOTE: These are random placeholders. Replace with real weather data API.")
    
    df = df.copy()
    
    # Synthetic weather (random but somewhat realistic ranges)
    np.random.seed(42)
    n = len(df)
    
    df['wind_speed'] = np.random.uniform(0, 30, n)  # 0-30 knots
    df['wave_height'] = np.random.uniform(0, 5, n)  # 0-5 meters
    df['sea_state'] = np.random.randint(0, 9, n)    # Beaufort 0-8
    df['visibility'] = np.random.uniform(1, 10, n)  # 1-10 nm
    df['precipitation'] = np.random.exponential(0.5, n)  # mm/hr
    df['air_temp'] = np.random.uniform(-5, 35, n)   # celsius
    df['sea_temp'] = np.random.uniform(0, 30, n)    # celsius
    df['current_speed'] = np.random.uniform(0, 3, n)  # 0-3 knots
    df['current_direction'] = np.random.uniform(0, 360, n)  # degrees
    
    print(f"✓ Added {len(WEATHER_FEATURES)} weather features")
    
    return df

def train_with_features(X, y_dest, y_eta, model_type='xgb', seed=42):
    """
    Train models and return test metrics.
    
    Args:
        X: Feature matrix
        y_dest: Destination labels
        y_eta: ETA targets
        model_type: Model type ('xgb', 'rf', etc.)
        seed: Random seed
    
    Returns:
        Dict with metrics
    """
    from src.models import ModelSpec, build_model
    
    # Filter to classes with enough samples for stratification
    unique, counts = np.unique(y_dest, return_counts=True)
    valid_classes = unique[counts >= 2]  # Need at least 2 samples per class
    
    mask = np.isin(y_dest, valid_classes)
    X = X[mask]
    y_dest = y_dest[mask]
    y_eta = y_eta[mask]
    
    # Re-encode labels to be contiguous
    y_dest_encoded = np.zeros_like(y_dest)
    for i, cls in enumerate(np.unique(y_dest)):
        y_dest_encoded[y_dest == cls] = i
    
    print(f"   Using {len(X)} samples with {len(np.unique(y_dest_encoded))} classes")
    
    # Split with stratification
    try:
        X_tr, X_te, y_dest_tr, y_dest_te, y_eta_tr, y_eta_te = train_test_split(
            X, y_dest_encoded, y_eta, test_size=0.2, random_state=seed, stratify=y_dest_encoded
        )
    except ValueError:
        # If stratification fails, do random split
        X_tr, X_te, y_dest_tr, y_dest_te, y_eta_tr, y_eta_te = train_test_split(
            X, y_dest_encoded, y_eta, test_size=0.2, random_state=seed
        )
    
    # Train destination classifier
    dest_spec = ModelSpec(task='dest', kind=model_type)
    dest_model = build_model(dest_spec)
    dest_model.fit(X_tr, y_dest_tr)
    dest_acc = accuracy_score(y_dest_te, dest_model.predict(X_te))
    
    # Train ETA regressor
    eta_spec = ModelSpec(task='eta', kind=model_type)
    eta_model = build_model(eta_spec)
    eta_model.fit(X_tr, y_eta_tr)
    eta_mae = mean_absolute_error(y_eta_te, eta_model.predict(X_te))
    
    return {
        'dest_accuracy': dest_acc,
        'eta_mae': eta_mae,
        'n_features': X.shape[1]
    }

def ablation_experiment(df, model_type='xgb', max_samples=10000, top_k_classes=20):
    """
    Run ablation study: baseline vs. with weather features.
    
    Args:
        df: DataFrame with all features including weather
        model_type: Model type to use
        max_samples: Maximum samples to use (for speed)
        top_k_classes: Use only top-K most frequent destinations
    
    Returns:
        Dict with results for both conditions
    """
    print("\n" + "=" * 60)
    print("Running Ablation Experiment")
    print("=" * 60)
    
    # Sample data if too large
    if len(df) > max_samples:
        print(f"Sampling {max_samples} from {len(df)} rows for faster training...")
        df = df.sample(max_samples, random_state=42)
    
    # Prepare targets
    if 'port_label' in df.columns:
        # Keep only top-K most frequent destinations
        top_destinations = df['port_label'].value_counts().head(top_k_classes).index
        df = df[df['port_label'].isin(top_destinations)]
        print(f"Using top-{top_k_classes} destinations, {len(df)} samples remaining")
        
        y_dest, _ = pd.factorize(df['port_label'].astype(str))
    else:
        y_dest = np.zeros(len(df))
    
    if 'eta_minutes' in df.columns:
        y_eta = df['eta_minutes'].fillna(0).values
    else:
        y_eta = np.zeros(len(df))
    
    print(f"Destination classes: {len(np.unique(y_dest))}")
    print(f"ETA range: {y_eta.min():.2f} - {y_eta.max():.2f} minutes")
    
    # Baseline features (no weather)
    exclude = ['mmsi', 'timestamp', 'port_label', 'eta_minutes'] + WEATHER_FEATURES
    # Get numeric columns only
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    baseline_cols = [c for c in numeric_cols if c not in exclude]
    X_baseline = df[baseline_cols].fillna(0).values
    
    print(f"\n1. Baseline (no weather): {len(baseline_cols)} features")
    baseline_results = train_with_features(X_baseline, y_dest, y_eta, model_type)
    print(f"   Dest Accuracy: {baseline_results['dest_accuracy']:.4f}")
    print(f"   ETA MAE: {baseline_results['eta_mae']:.2f} min")
    
    # With weather features
    exclude_weather = ['mmsi', 'timestamp', 'port_label', 'eta_minutes']
    # Get numeric columns only
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    weather_cols = [c for c in numeric_cols if c not in exclude_weather]
    X_weather = df[weather_cols].fillna(0).values
    
    print(f"\n2. With weather: {len(weather_cols)} features")
    weather_results = train_with_features(X_weather, y_dest, y_eta, model_type)
    print(f"   Dest Accuracy: {weather_results['dest_accuracy']:.4f}")
    print(f"   ETA MAE: {weather_results['eta_mae']:.2f} min")
    
    # Compute improvement
    dest_improvement = weather_results['dest_accuracy'] - baseline_results['dest_accuracy']
    eta_improvement = baseline_results['eta_mae'] - weather_results['eta_mae']  # lower is better
    
    print("\n" + "=" * 60)
    print("Results Summary")
    print("=" * 60)
    print(f"Destination Accuracy:")
    print(f"  Baseline:     {baseline_results['dest_accuracy']:.4f}")
    print(f"  With Weather: {weather_results['dest_accuracy']:.4f}")
    print(f"  Improvement:  {dest_improvement:+.4f} ({dest_improvement*100:+.2f}%)")
    print(f"\nETA MAE:")
    print(f"  Baseline:     {baseline_results['eta_mae']:.2f} min")
    print(f"  With Weather: {weather_results['eta_mae']:.2f} min")
    print(f"  Improvement:  {eta_improvement:+.2f} min")
    
    return {
        'baseline': baseline_results,
        'weather': weather_results,
        'improvement': {
            'dest_acc': dest_improvement,
            'eta_mae': eta_improvement
        }
    }

def main():
    parser = argparse.ArgumentParser(description='Weather/sea-state ablation experiments')
    parser.add_argument('--config', default='configs/baseline.yaml', help='Config file')
    parser.add_argument('--data', default='data/feat.parquet', help='Feature data')
    parser.add_argument('--mode', default='ablation', choices=['generate', 'ablation'],
                        help='Mode: generate synthetic weather or run ablation')
    parser.add_argument('--model', default='xgb', choices=['xgb', 'rf', 'lgbm'],
                        help='Model type for ablation')
    parser.add_argument('--output', default='data/feat_with_weather.parquet',
                        help='Output path for data with weather')
    parser.add_argument('--max_samples', type=int, default=10000,
                        help='Maximum samples for ablation (for speed)')
    parser.add_argument('--top_k', type=int, default=20,
                        help='Use only top-K most frequent destinations')
    args = parser.parse_args()
    
    print("=" * 60)
    print("Weather/Sea-State Ablation Framework")
    print("=" * 60)
    print("\nNOTE: This uses synthetic weather data for demonstration.")
    print("For production, integrate real weather APIs:")
    print("  - NOAA GFS: https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast")
    print("  - OpenWeather Marine: https://openweathermap.org/api/marine-weather")
    print("  - Copernicus Marine: https://marine.copernicus.eu/")
    print("=" * 60)
    
    # Load data
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"\nError: Data file not found: {data_path}")
        print("Run data pipeline first:")
        print("  python -m src.data_prep --input demo_data/sample_ais.csv --output data/clean.parquet")
        print("  python -m src.features --input data/clean.parquet --output data/feat.parquet")
        return
    
    print(f"\nLoading data from {data_path}...")
    df = pd.read_parquet(data_path)
    print(f"Loaded {len(df)} samples")
    
    if args.mode == 'generate':
        # Generate synthetic weather and save
        df_weather = generate_synthetic_weather(df)
        
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_weather.to_parquet(output_path)
        print(f"\n✓ Saved data with weather to {output_path}")
        
    elif args.mode == 'ablation':
        # Run ablation experiment
        # First add weather if not present
        if not any(f in df.columns for f in WEATHER_FEATURES):
            print("\nWeather features not found, generating synthetic data...")
            df = generate_synthetic_weather(df)
        
        # Run experiment
        results = ablation_experiment(df, model_type=args.model, 
                                      max_samples=args.max_samples,
                                      top_k_classes=args.top_k)
        
        # Save results
        output_dir = Path('artifacts')
        output_dir.mkdir(parents=True, exist_ok=True)
        results_path = output_dir / 'weather_ablation_results.txt'
        
        with open(results_path, 'w') as f:
            f.write("Weather Ablation Experiment Results\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Model: {args.model}\n\n")
            f.write(f"Baseline (no weather):\n")
            f.write(f"  Features: {results['baseline']['n_features']}\n")
            f.write(f"  Dest Accuracy: {results['baseline']['dest_accuracy']:.4f}\n")
            f.write(f"  ETA MAE: {results['baseline']['eta_mae']:.2f} min\n\n")
            f.write(f"With Weather:\n")
            f.write(f"  Features: {results['weather']['n_features']}\n")
            f.write(f"  Dest Accuracy: {results['weather']['dest_accuracy']:.4f}\n")
            f.write(f"  ETA MAE: {results['weather']['eta_mae']:.2f} min\n\n")
            f.write(f"Improvement:\n")
            f.write(f"  Dest Accuracy: {results['improvement']['dest_acc']:+.4f}\n")
            f.write(f"  ETA MAE: {results['improvement']['eta_mae']:+.2f} min\n")
        
        print(f"\n✓ Results saved to {results_path}")
    
    print("\n✓ Weather ablation complete!")

if __name__ == '__main__':
    main()
