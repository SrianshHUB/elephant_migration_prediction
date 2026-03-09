"""
LSTM model training logic.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict
import numpy as np

from .dataset import ElephantMovementDataset


def train_model(X_train_f, X_train_r, y_train, 
                X_val_f, X_val_r, y_val, 
                model, config, verbose: bool = True) -> Tuple[nn.Module, StandardScaler, Dict]:
    """
    Train LSTM model with embeddings for region prediction.
    """
    if verbose:
        print(f"\n{'='*80}")
        print("TRAINING ENHANCED LSTM MODEL")
        print("=" * 80)
    
    # Normalize features
    scaler = StandardScaler()
    X_train_f_scaled = scaler.fit_transform(X_train_f.reshape(-1, X_train_f.shape[-1])).reshape(X_train_f.shape)
    X_val_f_scaled = scaler.transform(X_val_f.reshape(-1, X_val_f.shape[-1])).reshape(X_val_f.shape)
    
    # Create datasets and dataloaders
    train_dataset = ElephantMovementDataset(X_train_f_scaled, X_train_r, y_train)
    val_dataset = ElephantMovementDataset(X_val_f_scaled, X_val_r, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    
    # Loss and optimizer
    # Regression: MSE Loss
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), 
                           lr=config.LEARNING_RATE, 
                           weight_decay=getattr(config, 'WEIGHT_DECAY', 0))
    
    # Add Learning Rate Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    if verbose:
        print(f"\nTraining parameters:")
        print(f"  Epochs: {config.NUM_EPOCHS}")
        print(f"  Batch size: {config.BATCH_SIZE}")
        print(f"  Learning rate: {config.LEARNING_RATE}")
        print(f"  Weight decay: {getattr(config, 'WEIGHT_DECAY', 0)}")
    
    # Training loop
    train_losses = []
    val_losses = []
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(config.NUM_EPOCHS):
        model.train()
        train_loss = 0.0
        
        for batch_f, batch_r, batch_y in train_loader:
            optimizer.zero_grad()
            # Regression model only needs features
            outputs = model(batch_f)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch_f, batch_r, batch_y in val_loader:
                outputs = model(batch_f)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        # Update Scheduler
        scheduler.step(val_loss)
        
        if verbose and ((epoch + 1) % 5 == 0 or epoch == 0):
            print(f"Epoch [{epoch+1}/{config.NUM_EPOCHS}] - "
                  f"Train Loss (MSE): {train_loss:.6f}, "
                  f"Val Loss (MSE): {val_loss:.6f}, "
                  f"LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Early Stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best state dict
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= getattr(config, 'EARLY_STOPPING_PATIENCE', 10):
                if verbose:
                    print(f"\nEarly stopping at epoch {epoch+1}")
                model.load_state_dict(best_model_state)
                break
    
    return model, scaler, {
        'train_losses': train_losses,
        'val_losses': val_losses
    }
