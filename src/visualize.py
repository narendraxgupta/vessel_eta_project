# src/visualize.py
"""
Generate route heatmaps for vessel trajectories.
Usage: python -m src.visualize --input data/clean.parquet --output artifacts/route_heatmap.html
"""
import argparse
import pandas as pd
import folium
from folium.plugins import HeatMap
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path

def create_route_heatmap(df, output_path='artifacts/route_heatmap.html'):
    """
    Create an interactive Folium heatmap of vessel routes colored by destination.
    
    Args:
        df: DataFrame with lat, lon, port_label columns
        output_path: Where to save the HTML map
    """
    print(f"Creating route heatmap from {len(df)} points...")
    
    # Get center coordinates
    center_lat = df['lat'].mean()
    center_lon = df['lon'].mean()
    
    # Create base map
    m = folium.Map(location=[center_lat, center_lon], zoom_start=6, tiles='OpenStreetMap')
    
    # Group by destination
    if 'port_label' in df.columns:
        for port, group in df.groupby('port_label'):
            # Sample if too many points
            if len(group) > 5000:
                group = group.sample(5000, random_state=42)
            
            # Create heatmap layer for this destination
            heat_data = [[row['lat'], row['lon']] for _, row in group.iterrows()]
            
            # Add to map with label
            HeatMap(
                heat_data,
                min_opacity=0.2,
                max_opacity=0.8,
                radius=10,
                blur=15,
                name=f'Route to {port}'
            ).add_to(m)
    else:
        # No port labels - single heatmap
        heat_data = [[row['lat'], row['lon']] for _, row in df.iterrows()]
        HeatMap(heat_data, min_opacity=0.3, radius=12, blur=15).add_to(m)
    
    # Add layer control if multiple destinations
    if 'port_label' in df.columns and df['port_label'].nunique() > 1:
        folium.LayerControl().add_to(m)
    
    # Save
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    m.save(output_path)
    print(f"✓ Saved interactive heatmap to {output_path}")
    
    return m

def create_trajectory_plot(df, output_path='artifacts/trajectory_plot.png', max_vessels=10):
    """
    Create a matplotlib plot showing individual vessel trajectories.
    
    Args:
        df: DataFrame with lat, lon, mmsi, port_label columns
        output_path: Where to save the plot
        max_vessels: Maximum number of vessels to plot
    """
    print(f"Creating trajectory plot...")
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Get unique vessels
    if 'mmsi' not in df.columns:
        print("Warning: No mmsi column found, skipping trajectory plot")
        return
    
    vessels = df['mmsi'].unique()[:max_vessels]
    colors = plt.cm.tab20(range(len(vessels)))
    
    for i, mmsi in enumerate(vessels):
        vessel_data = df[df['mmsi'] == mmsi].sort_values('timestamp')
        
        if len(vessel_data) < 2:
            continue
        
        label = f"MMSI {mmsi}"
        if 'port_label' in df.columns:
            port = vessel_data['port_label'].iloc[0]
            label = f"{mmsi} → {port}"
        
        ax.plot(vessel_data['lon'], vessel_data['lat'], 
                marker='o', markersize=2, linewidth=1, 
                color=colors[i], alpha=0.7, label=label)
    
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title('Vessel Trajectories')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved trajectory plot to {output_path}")
    plt.close()

def create_density_plot(df, output_path='artifacts/density_plot.png'):
    """
    Create a 2D density plot of vessel positions.
    
    Args:
        df: DataFrame with lat, lon columns
        output_path: Where to save the plot
    """
    print(f"Creating density plot...")
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 2D histogram
    h = ax.hist2d(df['lon'], df['lat'], bins=100, cmap='hot', cmin=1)
    plt.colorbar(h[3], ax=ax, label='Number of AIS points')
    
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title('Vessel Position Density')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved density plot to {output_path}")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Generate route visualizations')
    parser.add_argument('--input', default='data/clean.parquet', help='Input parquet file with AIS data')
    parser.add_argument('--output', default='artifacts/route_heatmap.html', help='Output HTML file')
    parser.add_argument('--max_points', type=int, default=50000, help='Maximum points to plot')
    parser.add_argument('--types', nargs='+', default=['heatmap', 'trajectory', 'density'],
                        choices=['heatmap', 'trajectory', 'density'],
                        help='Types of visualizations to create')
    args = parser.parse_args()
    
    # Load data
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        return
    
    print(f"Loading data from {input_path}...")
    df = pd.read_parquet(input_path)
    print(f"Loaded {len(df)} rows")
    
    # Validate required columns
    required = ['lat', 'lon']
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"Error: Missing required columns: {missing}")
        return
    
    # Sample if too large
    if len(df) > args.max_points:
        print(f"Sampling {args.max_points} points from {len(df)} total...")
        df = df.sample(args.max_points, random_state=42)
    
    # Create visualizations
    if 'heatmap' in args.types:
        create_route_heatmap(df, args.output)
    
    if 'trajectory' in args.types:
        output_base = Path(args.output).stem
        traj_path = f'artifacts/{output_base}_trajectories.png'
        create_trajectory_plot(df, traj_path)
    
    if 'density' in args.types:
        output_base = Path(args.output).stem
        dens_path = f'artifacts/{output_base}_density.png'
        create_density_plot(df, dens_path)
    
    print("\n✓ Visualization complete!")

if __name__ == '__main__':
    main()
