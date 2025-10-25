# src/create_flowchart.py
"""
Generate system architecture flowchart.
Usage: python -m src.create_flowchart --output docs/flowchart.png
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path
import argparse

def create_flowchart(output_path='docs/flowchart.png'):
    """
    Create a flowchart showing the complete pipeline.
    
    Pipeline stages:
    1. Raw AIS Data
    2. Data Preparation
    3. Feature Engineering
    4. Model Training
    5. Evaluation
    6. Deployment (Streamlit Demo)
    """
    
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    # Colors
    data_color = '#E3F2FD'      # Light blue
    process_color = '#FFF9C4'   # Light yellow
    model_color = '#C8E6C9'     # Light green
    output_color = '#FFE0B2'    # Light orange
    
    # Box parameters
    box_width = 3
    box_height = 0.8
    x_center = 5
    
    # Define boxes (y, label, color, description)
    boxes = [
        (11, 'Raw AIS Data', data_color, 'CSV: timestamp, lat, lon,\nsog, cog, mmsi, port_label'),
        (9.5, 'Data Preparation\n(data_prep.py)', process_color, 'Validation, sorting,\ntime alignment'),
        (8, 'ETA Target Computation\n(compute_eta.py)', process_color, 'Calculate time to arrival\nper vessel/destination'),
        (6.5, 'Feature Engineering\n(features.py)', process_color, 'd_sog, d_cog, d_lat, d_lon,\nacc, turn_rate'),
        (5, 'Model Training', model_color, 'XGBoost / SVM / RF /\nLightGBM / CatBoost'),
        (3.5, 'Dual-Task Models', model_color, 'Destination Classifier\n+ ETA Regressor'),
        (2, 'Evaluation\n(evaluate.py)', process_color, 'Accuracy, Top-K,\nMAE, R², Confusion Matrix'),
        (0.5, 'Deployment\n(Streamlit Demo)', output_color, 'Interactive map,\npredictions, visualizations')
    ]
    
    # Draw boxes
    box_objects = []
    for y, label, color, desc in boxes:
        # Main box
        box = FancyBboxPatch(
            (x_center - box_width/2, y - box_height/2),
            box_width, box_height,
            boxstyle="round,pad=0.1",
            edgecolor='black',
            facecolor=color,
            linewidth=2
        )
        ax.add_patch(box)
        box_objects.append((y, box))
        
        # Label
        ax.text(x_center, y, label, 
                ha='center', va='center', 
                fontsize=11, fontweight='bold')
        
        # Description
        ax.text(x_center, y - 0.6, desc,
                ha='center', va='top',
                fontsize=8, style='italic', color='#555')
    
    # Draw arrows
    for i in range(len(box_objects) - 1):
        y1, _ = box_objects[i]
        y2, _ = box_objects[i + 1]
        
        arrow = FancyArrowPatch(
            (x_center, y1 - box_height/2 - 0.05),
            (x_center, y2 + box_height/2 + 0.05),
            arrowstyle='->,head_width=0.4,head_length=0.3',
            color='black',
            linewidth=2,
            mutation_scale=20
        )
        ax.add_patch(arrow)
    
    # Add side annotations
    # Input/Output types
    ax.text(1, 11, 'Input', fontsize=10, color='#1976D2', fontweight='bold')
    ax.text(1, 0.5, 'Output', fontsize=10, color='#F57C00', fontweight='bold')
    
    # Alternative models branch
    ax.text(8.5, 5, 'Models:\n• LogReg\n• XGBoost\n• SVM\n• Random Forest\n• LightGBM\n• CatBoost\n• GRU (seq)',
            fontsize=8, bbox=dict(boxstyle='round', facecolor='#E8F5E9', alpha=0.8))
    
    # Evaluation metrics branch
    ax.text(8.5, 2, 'Metrics:\n• Top-1/3/5 Acc\n• MAE, RMSE\n• R² Score\n• Confusion Matrix',
            fontsize=8, bbox=dict(boxstyle='round', facecolor='#FFF3E0', alpha=0.8))
    
    # Title
    ax.text(5, 11.8, 'Vessel ETA Prediction Pipeline',
            fontsize=16, fontweight='bold', ha='center')
    
    # Subtitle
    ax.text(5, 11.5, 'Dual-Task Learning: Destination Classification + ETA Regression',
            fontsize=10, ha='center', style='italic', color='#555')
    
    # Legend
    legend_elements = [
        mpatches.Patch(color=data_color, label='Data'),
        mpatches.Patch(color=process_color, label='Processing'),
        mpatches.Patch(color=model_color, label='ML Models'),
        mpatches.Patch(color=output_color, label='Deployment')
    ]
    ax.legend(handles=legend_elements, loc='lower left', fontsize=9)
    
    # Save
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Flowchart saved to {output_path}")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Generate system flowchart')
    parser.add_argument('--output', default='docs/flowchart.png', help='Output path')
    args = parser.parse_args()
    
    print("=" * 60)
    print("Creating System Flowchart")
    print("=" * 60)
    
    create_flowchart(args.output)
    
    print("\n✓ Flowchart generation complete!")

if __name__ == '__main__':
    main()
