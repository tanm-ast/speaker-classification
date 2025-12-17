"""
Main training script for CMT speaker classification
Supports both conventional ML and foundation model approaches
"""

import argparse
import yaml
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import WandbLogger
import wandb
import pdb

from src.data_loader import SpeakerDataModule
from src.models.conventional_ml import ConventionalMLModel, EnsembleModel
from src.models.foundation_model import FoundationModelClassifier, HybridModel


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_model(config: dict) -> pl.LightningModule:
    """Create model based on configuration"""
    model_type = config['model']['type']
    model_params = config['model']['params']
    
    if model_type == 'conventional_ml':
        return ConventionalMLModel(**model_params)
    elif model_type == 'ensemble':
        return EnsembleModel(**model_params)
    elif model_type == 'foundation':
        return FoundationModelClassifier(**model_params)
    elif model_type == 'hybrid':
        return HybridModel(**model_params)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def train(config_path: str, run_name: str = None):
    """Main training function"""
    
    # Load config
    config = load_config(config_path)
    
    # Set seeds
    seed = config.get('seed', 42)
    pl.seed_everything(seed, workers=True)
    
    # Create data module
    data_config = config['data']
    data_module = SpeakerDataModule(
        train_path=data_config['train_path'],
        test_path=data_config['test_path'],
        labels_path=data_config['labels_path'],
        batch_size=data_config.get('batch_size', 32),
        num_workers=data_config.get('num_workers', 4),
        val_split=data_config.get('val_split', 0.2),
        augment=data_config.get('augment', True),
        random_seed=seed
    )
    
    # Setup data
    data_module.setup()
    
    
    # Print data statistics
    print("\n" + "="*60)
    print("DATA STATISTICS")
    print("="*60)
    print(f"Training samples: {len(data_module.train_blocks)}")
    print(f"Validation samples: {len(data_module.val_blocks)}")
    print(f"Test samples: {len(data_module.test_blocks)}")
    print("\nClass distribution (train):")
    class_dist = data_module.get_class_distribution()
    for label, count in sorted(class_dist.items()):
        print(f"  Speaker {label}: {count} blocks")
    print("="*60 + "\n")
    
    # Create model
    model = get_model(config)
    
    print("="*60)
    print("MODEL ARCHITECTURE")
    print("="*60)
    print(model)
    print("="*60 + "\n")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print()
    
    # Setup callbacks
    checkpoint_dir = config.get('checkpoint_dir', 'checkpoints')
    if run_name:
        checkpoint_dir = f"{checkpoint_dir}/{run_name}"
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename='best-{epoch:02d}-{val/acc:.4f}',
        monitor='val/acc',
        mode='max',
        save_top_k=3,
        save_last=True,
        verbose=True
    )
    
    early_stop_callback = EarlyStopping(
        monitor='val/acc',
        patience=config.get('early_stopping_patience', 15),
        mode='max',
        verbose=True,
        min_delta=0.001
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    
    # Setup logger
    use_wandb = config.get('use_wandb', False)
    if use_wandb:
        if run_name is None:
            run_name = f"{config['model']['type']}_{config['model']['params'].get('feature_extractor_type', 'default')}"
        
        logger = WandbLogger(
            project=config.get('wandb_project', 'cmt-speaker-classification'),
            name=run_name,
            save_dir='outputs/wandb',
            log_model=True
        )
        # Log config
        logger.experiment.config.update(config)
    else:
        logger = None
    
    # Create trainer
    trainer_config = config.get('trainer', {})
    trainer = pl.Trainer(
        max_epochs=trainer_config.get('max_epochs', 100),
        accelerator=trainer_config.get('accelerator', 'auto'),
        devices=trainer_config.get('devices', 1),
        callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
        logger=logger,
        log_every_n_steps=10,
        gradient_clip_val=trainer_config.get('gradient_clip_val', 1.0),
        accumulate_grad_batches=trainer_config.get('accumulate_grad_batches', 1),
        precision=trainer_config.get('precision', '32'),  # String for PL 2.x
        deterministic=True,
        enable_progress_bar=trainer_config.get('enable_progress_bar', True),
        enable_model_summary=trainer_config.get('enable_model_summary', True)
    )
    
    # Train
    print("="*60)
    print("STARTING TRAINING")
    print("="*60)
    print(f"Run name: {run_name}")
    print(f"Max epochs: {trainer.max_epochs}")
    print(f"Device: {trainer_config.get('accelerator', 'auto')}")
    print("="*60 + "\n")
    
    
    trainer.fit(model, data_module)
    
    # Print best results
    print("\n" + "="*60)
    print("TRAINING COMPLETED")
    print("="*60)
    print(f"Best validation accuracy: {checkpoint_callback.best_model_score:.4f}")
    print(f"Best model saved to: {checkpoint_callback.best_model_path}")
    print("="*60)
    
    # Test on validation set with best model
    print("\nLoading best model for final evaluation...")
    best_model = type(model).load_from_checkpoint(
        checkpoint_callback.best_model_path
    )
    
    val_results = trainer.validate(best_model, data_module.val_dataloader())
    
    print("\n" + "="*60)
    print("FINAL VALIDATION RESULTS")
    print("="*60)
    for result in val_results:
        for key, value in result.items():
            if 'val/' in key:
                print(f"{key}: {value:.4f}")
    print("="*60)
    
    if use_wandb:
        wandb.finish()
    
    return checkpoint_callback.best_model_path


def main():
    parser = argparse.ArgumentParser(
        description='Train speaker classification model'
    )
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to config file'
    )
    parser.add_argument(
        '--name',
        type=str,
        default=None,
        help='Run name for logging'
    )
    
    args = parser.parse_args()
    
    train(args.config, args.name)


if __name__ == '__main__':
    main()