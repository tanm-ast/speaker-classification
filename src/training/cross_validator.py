"""
Cross-validation utilities for hyperparameter tuning
"""

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import WandbLogger
import numpy as np
from typing import Dict, List, Any, Callable
import wandb
from torch.utils.data import DataLoader, Subset
from ..data_loader import TimeSeriesBlockDataset, collate_fn, get_kfold_splits


class CrossValidator:
    """K-Fold cross-validation with hyperparameter tuning"""
    
    def __init__(self,
                 model_class: type,
                 blocks: List[np.ndarray],
                 labels: List[int],
                 n_splits: int = 5,
                 batch_size: int = 32,
                 max_epochs: int = 50,
                 accelerator: str = 'auto',
                 devices: int = 1,
                 project_name: str = 'cmt-speaker-classification',
                 random_seed: int = 42):
        
        self.model_class = model_class
        self.blocks = blocks
        self.labels = labels
        self.n_splits = n_splits
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.accelerator = accelerator
        self.devices = devices
        self.project_name = project_name
        self.random_seed = random_seed
        
        # Generate k-fold splits
        self.splits = get_kfold_splits(blocks, labels, n_splits, random_seed)
    
    def run_cv(self, hyperparams: Dict[str, Any], 
               run_name: str = None) -> Dict[str, float]:
        """
        Run cross-validation with given hyperparameters
        
        Args:
            hyperparams: Dictionary of model hyperparameters
            run_name: Name for this CV run
            
        Returns:
            Dictionary with mean and std of metrics across folds
        """
        fold_results = []
        
        print("\n" + "="*60)
        print(f"Starting {self.n_splits}-Fold Cross-Validation")
        if run_name:
            print(f"Run: {run_name}")
        print("="*60)
        print(f"Hyperparameters: {hyperparams}")
        print()
        
        for fold_idx, (train_idx, val_idx) in enumerate(self.splits):
            print(f"\n--- Fold {fold_idx + 1}/{self.n_splits} ---")
            
            # Create fold-specific run name
            fold_name = f"{run_name}_fold{fold_idx}" if run_name else f"fold{fold_idx}"
            
            # Train on this fold
            results = self._train_fold(
                train_idx, val_idx, hyperparams, fold_name
            )
            
            fold_results.append(results)
            
            print(f"Fold {fold_idx + 1} Results:")
            print(f"  Val Acc: {results['val_acc']:.4f}")
            print(f"  Val F1: {results['val_f1']:.4f}")
            print(f"  Worst Speaker Acc: {results['worst_speaker_acc']:.4f}")
        
        # Aggregate results
        metrics = ['val_acc', 'val_f1', 'worst_speaker_acc']
        aggregated = {}
        
        for metric in metrics:
            values = [r[metric] for r in fold_results]
            aggregated[f'{metric}_mean'] = np.mean(values)
            aggregated[f'{metric}_std'] = np.std(values)
        
        print("\n" + "="*60)
        print("Cross-Validation Results")
        print("="*60)
        for metric in metrics:
            mean = aggregated[f'{metric}_mean']
            std = aggregated[f'{metric}_std']
            print(f"{metric}: {mean:.4f} ± {std:.4f}")
        print("="*60)
        
        return aggregated
    
    def _train_fold(self, train_idx: List[int], val_idx: List[int],
                   hyperparams: Dict[str, Any], fold_name: str
                   ) -> Dict[str, float]:
        """Train model on a single fold"""
        
        # Create datasets
        train_blocks = [self.blocks[i] for i in train_idx]
        train_labels = [self.labels[i] for i in train_idx]
        val_blocks = [self.blocks[i] for i in val_idx]
        val_labels = [self.labels[i] for i in val_idx]
        
        train_dataset = TimeSeriesBlockDataset(train_blocks, train_labels, 
                                               augment=True)
        val_dataset = TimeSeriesBlockDataset(val_blocks, val_labels, 
                                             augment=False)
        
        train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True,
            num_workers=4, collate_fn=collate_fn, pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=4, collate_fn=collate_fn, pin_memory=True
        )
        
        # Create model
        model = self.model_class(**hyperparams)
        
        # Setup callbacks
        checkpoint_callback = ModelCheckpoint(
            dirpath=f'checkpoints/{fold_name}',
            filename='best',
            monitor='val/acc',
            mode='max',
            save_top_k=1,
            save_last=True
        )
        
        early_stop_callback = EarlyStopping(
            monitor='val/acc',
            patience=10,
            mode='max',
            verbose=True
        )
        
        # Setup logger
        logger = WandbLogger(
            project=self.project_name,
            name=fold_name,
            save_dir='outputs/wandb'
        )
        
        # Create trainer
        trainer = pl.Trainer(
            max_epochs=self.max_epochs,
            accelerator=self.accelerator,
            devices=self.devices,
            callbacks=[checkpoint_callback, early_stop_callback],
            logger=logger,
            log_every_n_steps=10,
            enable_progress_bar=True,
            enable_model_summary=True,
            deterministic=True
        )
        
        # Train
        trainer.fit(model, train_loader, val_loader)
        
        # Get best validation metrics
        best_val_acc = checkpoint_callback.best_model_score.item()
        
        # Load best model and evaluate
        best_model = self.model_class.load_from_checkpoint(
            checkpoint_callback.best_model_path,
            **hyperparams
        )
        best_model.eval()
        
        # Compute additional metrics on validation set
        val_metrics = self._evaluate_model(best_model, val_loader)
        
        # Close wandb run
        wandb.finish()
        
        return {
            'val_acc': best_val_acc,
            'val_f1': val_metrics['f1'],
            'worst_speaker_acc': val_metrics['worst_speaker_acc']
        }
    
    def _evaluate_model(self, model: pl.LightningModule,
                       dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate model and return detailed metrics"""
        model.eval()
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in dataloader:
                blocks = batch['blocks'].to(model.device)
                labels = batch['labels'].to(model.device)
                lengths = batch['lengths'].to(model.device)
                
                logits = model(blocks, lengths)
                preds = torch.argmax(logits, dim=1)
                
                all_preds.append(preds.cpu())
                all_labels.append(labels.cpu())
        
        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        
        # Compute metrics
        from sklearn.metrics import f1_score, accuracy_score
        
        f1 = f1_score(all_labels.numpy(), all_preds.numpy(), average='macro')
        
        # Per-class accuracy
        num_classes = 9
        per_class_acc = []
        for c in range(num_classes):
            mask = all_labels == c
            if mask.sum() > 0:
                class_acc = (all_preds[mask] == all_labels[mask]).float().mean()
                per_class_acc.append(class_acc.item())
            else:
                per_class_acc.append(0.0)
        
        worst_speaker_acc = min(per_class_acc) if per_class_acc else 0.0
        
        return {
            'f1': f1,
            'worst_speaker_acc': worst_speaker_acc,
            'per_class_acc': per_class_acc
        }


class HyperparameterTuner:
    """
    Hyperparameter tuning using cross-validation
    Supports grid search and random search
    """
    
    def __init__(self, cross_validator: CrossValidator):
        self.cv = cross_validator
    
    def grid_search(self, param_grid: Dict[str, List[Any]],
                   metric: str = 'val_acc_mean') -> Dict[str, Any]:
        """
        Grid search over hyperparameter space
        
        Args:
            param_grid: Dictionary mapping parameter names to lists of values
            metric: Metric to optimize
            
        Returns:
            Best hyperparameters and results
        """
        from itertools import product
        
        # Generate all combinations
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        
        all_results = []
        
        for params_tuple in product(*values):
            params = dict(zip(keys, params_tuple))
            
            run_name = "_".join([f"{k}={v}" for k, v in params.items()])
            
            print(f"\n{'='*60}")
            print(f"Testing: {params}")
            print(f"{'='*60}")
            
            results = self.cv.run_cv(params, run_name)
            results['params'] = params
            
            all_results.append(results)
        
        # Find best
        best_idx = np.argmax([r[metric] for r in all_results])
        best_result = all_results[best_idx]
        
        print("\n" + "="*60)
        print("BEST HYPERPARAMETERS FOUND")
        print("="*60)
        print(f"Params: {best_result['params']}")
        print(f"{metric}: {best_result[metric]:.4f}")
        print("="*60)
        
        return best_result
    
    def random_search(self, param_distributions: Dict[str, Callable],
                     n_iter: int = 10,
                     metric: str = 'val_acc_mean') -> Dict[str, Any]:
        """
        Random search over hyperparameter distributions
        
        Args:
            param_distributions: Dict mapping param names to sampling functions
            n_iter: Number of random samples
            metric: Metric to optimize
            
        Returns:
            Best hyperparameters and results
        """
        all_results = []
        
        for i in range(n_iter):
            # Sample parameters
            params = {k: v() for k, v in param_distributions.items()}
            
            run_name = f"random_search_{i}"
            
            print(f"\n{'='*60}")
            print(f"Iteration {i+1}/{n_iter}")
            print(f"Testing: {params}")
            print(f"{'='*60}")
            
            results = self.cv.run_cv(params, run_name)
            results['params'] = params
            
            all_results.append(results)
        
        # Find best
        best_idx = np.argmax([r[metric] for r in all_results])
        best_result = all_results[best_idx]
        
        print("\n" + "="*60)
        print("BEST HYPERPARAMETERS FOUND")
        print("="*60)
        print(f"Params: {best_result['params']}")
        print(f"{metric}: {best_result[metric]:.4f}")
        print("="*60)
        
        return best_result