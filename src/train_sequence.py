# src/train_sequence.py
"""
Train GRU/TCN sequence models for vessel ETA prediction using PyTorch Lightning.
Usage: python -m src.train_sequence --config configs/gru.yaml --model gru
"""
import argparse
import yaml
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from pathlib import Path
import joblib

class VesselSequenceDataset(Dataset):
    """Dataset that creates sequences from vessel trajectories."""
    
    def __init__(self, sequences, labels_dest, labels_eta, seq_len=20):
        """
        Args:
            sequences: List of arrays, each is (time_steps, features)
            labels_dest: List of destination labels
            labels_eta: List of ETA values
            seq_len: Fixed sequence length (pad/truncate)
        """
        self.sequences = sequences
        self.labels_dest = labels_dest
        self.labels_eta = labels_eta
        self.seq_len = seq_len
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        
        # Pad or truncate to seq_len
        if len(seq) < self.seq_len:
            # Pad with zeros
            padding = np.zeros((self.seq_len - len(seq), seq.shape[1]))
            seq = np.vstack([seq, padding])
        else:
            # Take last seq_len steps
            seq = seq[-self.seq_len:]
        
        return {
            'sequence': torch.FloatTensor(seq),
            'dest': torch.LongTensor([self.labels_dest[idx]])[0],
            'eta': torch.FloatTensor([self.labels_eta[idx]])[0]
        }

class GRUModel(pl.LightningModule):
    """GRU-based dual-task model for destination + ETA prediction."""
    
    def __init__(self, input_dim, num_classes, hidden_dim=128, num_layers=2, lr=1e-3):
        super().__init__()
        self.save_hyperparameters()
        
        self.gru = nn.GRU(
            input_dim, 
            hidden_dim, 
            num_layers=num_layers, 
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        
        # Destination classifier head
        self.dest_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        
        # ETA regressor head
        self.eta_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )
        
        self.criterion_ce = nn.CrossEntropyLoss()
        self.criterion_mse = nn.MSELoss()
    
    def forward(self, x):
        # x: (batch, seq_len, features)
        output, hidden = self.gru(x)
        
        # Use last hidden state
        last_hidden = output[:, -1, :]  # (batch, hidden_dim)
        
        dest_logits = self.dest_head(last_hidden)
        eta_pred = self.eta_head(last_hidden).squeeze(-1)
        
        return dest_logits, eta_pred
    
    def training_step(self, batch, batch_idx):
        seq = batch['sequence']
        dest_true = batch['dest']
        eta_true = batch['eta']
        
        dest_logits, eta_pred = self(seq)
        
        loss_dest = self.criterion_ce(dest_logits, dest_true)
        loss_eta = self.criterion_mse(eta_pred, eta_true)
        
        # Multi-task loss (equal weighting)
        loss = loss_dest + loss_eta
        
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_dest_loss', loss_dest)
        self.log('train_eta_loss', loss_eta)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        seq = batch['sequence']
        dest_true = batch['dest']
        eta_true = batch['eta']
        
        dest_logits, eta_pred = self(seq)
        
        loss_dest = self.criterion_ce(dest_logits, dest_true)
        loss_eta = self.criterion_mse(eta_pred, eta_true)
        loss = loss_dest + loss_eta
        
        # Accuracy
        dest_pred = torch.argmax(dest_logits, dim=1)
        acc = (dest_pred == dest_true).float().mean()
        
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_acc', acc, prog_bar=True)
        self.log('val_dest_loss', loss_dest)
        self.log('val_eta_loss', loss_eta)
        
        return loss
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss',
                'interval': 'epoch',
                'frequency': 1
            }
        }

def prepare_sequences(df, seq_len=20, min_seq_len=5):
    """
    Convert dataframe to sequences grouped by vessel (mmsi).
    
    Args:
        df: DataFrame with mmsi, timestamp, features, port_label, eta_minutes
        seq_len: Target sequence length
        min_seq_len: Minimum sequence length to keep
    
    Returns:
        sequences, dest_labels, eta_labels
    """
    print("Preparing sequences...")
    
    # Sort by vessel and time
    df = df.sort_values(['mmsi', 'timestamp'])
    
    # Get feature columns
    exclude = ['mmsi', 'timestamp', 'port_label', 'eta_minutes']
    feat_cols = [c for c in df.columns if c not in exclude]
    
    sequences = []
    dest_labels = []
    eta_labels = []
    
    # Group by vessel
    for mmsi, group in df.groupby('mmsi'):
        if len(group) < min_seq_len:
            continue
        
        # Extract features
        seq = group[feat_cols].values
        
        # Use FIRST point's destination and ETA as target (predicting from beginning)
        # Or use intermediate point for more realistic scenario
        # Here we use the middle point's ETA as a reasonable target
        mid_idx = len(group) // 2
        dest = group['port_label'].iloc[mid_idx]
        eta = group['eta_minutes'].iloc[mid_idx] if 'eta_minutes' in group.columns else 0.0
        
        sequences.append(seq)
        dest_labels.append(dest)
        eta_labels.append(eta)
    
    print(f"Created {len(sequences)} sequences from {df['mmsi'].nunique()} vessels")
    
    return sequences, dest_labels, eta_labels

def main():
    parser = argparse.ArgumentParser(description='Train sequence models (GRU/TCN)')
    parser.add_argument('--config', default='configs/gru.yaml', help='Config YAML file')
    parser.add_argument('--model', default='gru', choices=['gru', 'tcn'], help='Model architecture')
    parser.add_argument('--seq_len', type=int, default=20, help='Sequence length')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    args = parser.parse_args()
    
    print("=" * 60)
    print(f"Training {args.model.upper()} sequence model")
    print("=" * 60)
    
    # Load config if exists
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
        print(f"Loaded config from {config_path}")
    else:
        print(f"Warning: Config not found, using defaults")
        config = {}
    
    # Load data
    feat_path = Path('data/feat.parquet')
    if not feat_path.exists():
        print("Error: data/feat.parquet not found! Run data pipeline first.")
        return
    
    print("Loading features...")
    df = pd.read_parquet(feat_path)
    print(f"Loaded {len(df)} rows")
    
    # Prepare sequences
    sequences, dest_labels, eta_labels = prepare_sequences(df, args.seq_len)
    
    if not sequences:
        print("Error: No sequences created!")
        return
    
    # Encode destination labels
    le = LabelEncoder()
    dest_encoded = le.fit_transform(dest_labels)
    num_classes = len(le.classes_)
    
    print(f"Number of destination classes: {num_classes}")
    print(f"ETA range: {min(eta_labels):.1f} - {max(eta_labels):.1f} minutes")
    
    # Check for class imbalance
    unique, counts = np.unique(dest_encoded, return_counts=True)
    print(f"Class distribution: min={counts.min()}, max={counts.max()}, mean={counts.mean():.1f}")
    if num_classes > 100:
        print(f"Warning: {num_classes} classes is very high. Consider filtering to top-K destinations.")
    
    # Train/val split (80/20)
    n_train = int(0.8 * len(sequences))
    
    train_dataset = VesselSequenceDataset(
        sequences[:n_train], 
        dest_encoded[:n_train], 
        eta_labels[:n_train],
        seq_len=args.seq_len
    )
    
    val_dataset = VesselSequenceDataset(
        sequences[n_train:], 
        dest_encoded[n_train:], 
        eta_labels[n_train:],
        seq_len=args.seq_len
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    print(f"Train sequences: {len(train_dataset)}, Val sequences: {len(val_dataset)}")
    
    # Get input dimension
    input_dim = sequences[0].shape[1]
    print(f"Input dimension: {input_dim}")
    
    # Create model
    if args.model == 'gru':
        model = GRUModel(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dim=config.get('hidden_dim', 128),
            num_layers=config.get('num_layers', 2),
            lr=args.lr
        )
    else:
        # TCN not implemented yet
        print("TCN not implemented yet, using GRU")
        model = GRUModel(input_dim=input_dim, num_classes=num_classes, lr=args.lr)
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator='auto',
        devices=1,
        enable_progress_bar=True,
        enable_checkpointing=True,
        default_root_dir='artifacts/lightning_logs',
        log_every_n_steps=10
    )
    
    # Train
    print("\nStarting training...")
    trainer.fit(model, train_loader, val_loader)
    
    # Save
    Path('artifacts').mkdir(exist_ok=True)
    model_path = f'artifacts/{args.model}_model.ckpt'
    trainer.save_checkpoint(model_path)
    
    # Save label encoder
    joblib.dump(le, 'artifacts/dest_label_encoder.pkl')
    
    print(f"\n✓ Training complete!")
    print(f"✓ Model saved to {model_path}")
    print(f"✓ Label encoder saved to artifacts/dest_label_encoder.pkl")

if __name__ == '__main__':
    main()
