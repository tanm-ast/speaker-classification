"""
Base model classes for speaker classification - FIXED VERSION
"""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from torchmetrics import Accuracy, F1Score, ConfusionMatrix
from typing import Dict, Any
import wandb


class BaseSpeakerModel(pl.LightningModule):
    """Base PyTorch Lightning module for speaker classification"""
    
    def __init__(self, num_classes: int = 9, learning_rate: float = 1e-3,
                 weight_decay: float = 1e-4, scheduler_patience: int = 5):
        super().__init__()
        self.save_hyperparameters()
        
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.scheduler_patience = scheduler_patience
        
        # Metrics
        self.train_acc = Accuracy(task='multiclass', num_classes=num_classes)
        self.val_acc = Accuracy(task='multiclass', num_classes=num_classes)
        self.val_f1 = F1Score(task='multiclass', num_classes=num_classes, 
                             average='macro')
        
        # Track predictions and labels for confusion matrix
        self.validation_step_outputs = []
    
    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Forward pass - to be implemented by subclasses"""
        raise NotImplementedError
    
    def training_step(self, batch: Dict[str, torch.Tensor], 
                     batch_idx: int) -> torch.Tensor:
        """Training step"""
        blocks = batch['blocks']
        labels = batch['labels']
        lengths = batch['lengths']
        
        # Forward pass
        logits = self(blocks, lengths)
        loss = nn.functional.cross_entropy(logits, labels)
        
        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        acc = self.train_acc(preds, labels)
        
        # Log metrics
        self.log('train/loss', loss, on_step=True, on_epoch=True, 
                prog_bar=True)
        self.log('train/acc', acc, on_step=False, on_epoch=True, 
                prog_bar=True)
        
        return loss
    
    def validation_step(self, batch: Dict[str, torch.Tensor],
                       batch_idx: int) -> None:
        """Validation step"""
        blocks = batch['blocks']
        labels = batch['labels']
        lengths = batch['lengths']
        
        # Forward pass
        logits = self(blocks, lengths)
        loss = nn.functional.cross_entropy(logits, labels)
        
        # Get predictions
        preds = torch.argmax(logits, dim=1)
        
        # Store outputs for epoch end (we'll compute metrics there)
        self.validation_step_outputs.append({
            'preds': preds,
            'labels': labels,
            'loss': loss
        })
        
        # Log loss
        self.log('val/loss', loss, on_step=False, on_epoch=True, 
                prog_bar=True)
    
    def on_validation_epoch_end(self) -> None:
        """Called at the end of validation epoch - compute all metrics here"""
        if not self.validation_step_outputs:
            return
        
        # Concatenate all predictions and labels
        all_preds = torch.cat([x['preds'] for x in self.validation_step_outputs])
        all_labels = torch.cat([x['labels'] for x in self.validation_step_outputs])
        
        # Compute overall metrics
        from sklearn.metrics import accuracy_score, f1_score
        
        acc = accuracy_score(all_labels.cpu().numpy(), all_preds.cpu().numpy())
        f1 = f1_score(all_labels.cpu().numpy(), all_preds.cpu().numpy(), average='macro')
        
        # Compute per-class accuracy
        per_class_acc = []
        for class_id in range(self.num_classes):
            mask = all_labels == class_id
            if mask.sum() > 0:
                class_acc = (all_preds[mask] == all_labels[mask]).float().mean().item()
                per_class_acc.append(class_acc)
            else:
                per_class_acc.append(0.0)
        
        # Find worst speaker
        worst_speaker_acc = min(per_class_acc)
        worst_speaker_idx = per_class_acc.index(worst_speaker_acc)
        
        # Log overall metrics
        self.log('val/acc', acc, prog_bar=True)
        self.log('val/f1', f1)
        
        # Log per-class accuracy
        for i, class_acc in enumerate(per_class_acc):
            self.log(f'val/acc_speaker_{i}', class_acc)
        
        # Log worst speaker metrics
        self.log('val/worst_speaker_acc', worst_speaker_acc, prog_bar=True)
        self.log('val/worst_speaker_idx', float(worst_speaker_idx))
        
        # Log confusion matrix to wandb
        if self.logger and hasattr(self.logger, 'experiment'):
            try:
                from sklearn.metrics import confusion_matrix
                import numpy as np
                
                cm = confusion_matrix(all_labels.cpu().numpy(), all_preds.cpu().numpy())
                
                # Create wandb confusion matrix
                class_names = [f'Speaker {i}' for i in range(self.num_classes)]
                wandb.log({
                    "confusion_matrix": wandb.plot.confusion_matrix(
                        probs=None,
                        y_true=all_labels.cpu().numpy(),
                        preds=all_preds.cpu().numpy(),
                        class_names=class_names
                    )
                })
            except Exception as e:
                print(f"Warning: Could not log confusion matrix: {e}")
        
        # Clear outputs
        self.validation_step_outputs.clear()
    
    def predict_step(self, batch: Dict[str, torch.Tensor],
                    batch_idx: int) -> torch.Tensor:
        """Prediction step"""
        blocks = batch['blocks']
        lengths = batch['lengths']
        
        logits = self(blocks, lengths)
        preds = torch.argmax(logits, dim=1)
        
        return preds
    
    def configure_optimizers(self):
        """Configure optimizers and schedulers"""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=self.scheduler_patience,
            verbose=True
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val/acc',
                'interval': 'epoch',
                'frequency': 1
            }
        }


class FeatureExtractor(nn.Module):
    """Base feature extractor interface"""
    
    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Extract features from variable-length sequences
        
        Args:
            x: (batch, max_len, 12) - padded sequences
            lengths: (batch,) - actual lengths
            
        Returns:
            features: (batch, feature_dim)
        """
        raise NotImplementedError