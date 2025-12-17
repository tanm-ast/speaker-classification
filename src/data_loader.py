"""
Data loader for CMT speaker classification project
Handles loading and processing of time series blocks

Save this file as: src/data_loader.py
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict
import pytorch_lightning as pl
from sklearn.model_selection import StratifiedKFold
import pdb


class TimeSeriesBlockDataset(Dataset):
    """Dataset for variable-length time series blocks"""
    
    def __init__(self, blocks: List[np.ndarray], labels: List[int], 
                 augment: bool = False):
        """
        Args:
            blocks: List of 2D arrays, each shape (time_steps, 12)
            labels: List of speaker labels (0-8)
            augment: Whether to apply data augmentation
        """
        self.blocks = blocks
        self.labels = labels
        self.augment = augment
        
    def __len__(self) -> int:
        return len(self.blocks)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        block = self.blocks[idx].astype(np.float32)
        label = self.labels[idx]
        
        # Optional augmentation
        if self.augment:
            block = self._augment(block)
        
        return {
            'block': torch.FloatTensor(block),
            'label': torch.LongTensor([label])[0],
            'length': torch.LongTensor([len(block)])[0]
        }
    
    def _augment(self, block: np.ndarray) -> np.ndarray:
        """Apply data augmentation (time warping, noise)"""
        # Add small gaussian noise
        if np.random.random() > 0.5:
            noise = np.random.normal(0, 0.01, block.shape)
            block = block + noise
        
        # Time warping (simple version)
        if np.random.random() > 0.5:
            warp_factor = np.random.uniform(0.9, 1.1)
            new_len = int(len(block) * warp_factor)
            indices = np.linspace(0, len(block) - 1, new_len)
            block = np.array([block[int(i)] for i in indices])
        
        return block


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Custom collate function for variable-length sequences"""
    blocks = [item['block'] for item in batch]
    labels = torch.stack([item['label'] for item in batch])
    lengths = torch.stack([item['length'] for item in batch])
    
    # Pad sequences to max length in batch
    max_len = max(len(b) for b in blocks)
    padded_blocks = torch.zeros(len(blocks), max_len, blocks[0].shape[1])
    
    for i, block in enumerate(blocks):
        padded_blocks[i, :len(block), :] = block
    
    return {
        'blocks': padded_blocks,
        'labels': labels,
        'lengths': lengths
    }


class SpeakerDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for speaker classification
    Handles loading, splitting, and batching of time series blocks
    1. Loads data from text files   
    2. Splits into train/val/test sets with stratification
    3. Provides DataLoaders for training, validation, and testing  
    Args:
        train_path: Path to training data file
        test_path: Path to test data file
        labels_path: Path to training labels file
        batch_size: Batch size for DataLoaders
        num_workers: Number of workers for DataLoaders
        val_split: Fraction of training data to use for validation
        augment: Whether to apply data augmentation to training data
        random_seed: Random seed for reproducibility
    """
    
    def __init__(self, train_path: str, test_path: str, labels_path: str,
                 batch_size: int = 32, num_workers: int = 4,
                 val_split: float = 0.2, augment: bool = True,
                 random_seed: int = 42):
        super().__init__()
        self.train_path = train_path
        self.test_path = test_path
        self.labels_path = labels_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_split = val_split
        self.augment = augment
        self.random_seed = random_seed
        
        self.train_blocks = None
        self.val_blocks = None
        self.test_blocks = None
        
    def prepare_data(self):
        """Download or prepare data (called once)"""
        pass
    
    def setup(self, stage: str = None):
        """
        Load and split data
        """
        
        '''
        Load training data
        Each element in train_blocks is a 2D numpy array of shape (time_steps, 12) representing a single utterance
        Each element in train_labels is an integer label (0-8) corresponding to the speaker of that utterance
        '''
        train_blocks, train_labels = self._load_data(
            self.train_path, self.labels_path
        )
        
        # Load test data
        test_blocks, _ = self._load_data(self.test_path, None)

        # Inspect length (in time-steps) of each utterance
        train_block_len = [len(i) for i in train_blocks]
        
        assert len(train_blocks) == len(train_labels), "Mismatch in number of training blocks and labels"
        
        '''
        Split train into train/val with stratification 
        (i.e. each fold has same class distribution as overall data)
        '''
        train_idx, val_idx = self._stratified_split(
            train_labels, self.val_split, self.random_seed
        )
        
        '''
        _stratified_split returns indices for train and val splits
        Use these indices to create train and val sets
        '''
        self.train_blocks = [train_blocks[i] for i in train_idx]
        self.train_labels = [train_labels[i] for i in train_idx]
        
        self.val_blocks = [train_blocks[i] for i in val_idx]
        self.val_labels = [train_labels[i] for i in val_idx]
        
        self.test_blocks = test_blocks
        
        print(f"Train: {len(self.train_blocks)} blocks")
        print(f"Val: {len(self.val_blocks)} blocks")
        print(f"Test: {len(self.test_blocks)} blocks")
        print("Each block element is a 2D array of shape (time_steps, LPC_coefficients)")
        
        
    def _load_data(self, data_path: str, labels_path: str = None
                   ) -> Tuple[List[np.ndarray], List[int]]:
        """
        Load blocks from file
        """
        with open(data_path, 'r') as f:
            content = f.read().strip()
        
        # Split by double newline to get blocks
        block_strings = content.split('\n\n')
        blocks = []
        
        for block_str in block_strings:
            if block_str.strip():
                # Parse the lines in each block
                lines = block_str.strip().split('\n')
                block = []
                for line in lines:
                    # Each line has space-separated float values corresponding to LPC coefficients
                    values = [float(x) for x in line.strip().split()]
                    block.append(values)
                blocks.append(np.array(block))
        
        # Load labels if provided
        labels = None
        if labels_path:
            with open(labels_path, 'r') as f:
                label_counts = [int(x) for x in f.read().strip().split()]
            
            labels = []
            for label, count in enumerate(label_counts):
                # labels array has a label for each block corresponding to a single utterance
                labels.extend([label] * count)
        
        return blocks, labels
    
    def _stratified_split(self, labels: List[int], val_split: float,
                         random_seed: int) -> Tuple[List[int], List[int]]:
        """
        Create stratified train/val split
        Provides train/test indices to split data in train/test sets.

        The train/val folds are made by preserving 
        the percentage of samples for each class as in the original training set.
        """
        skf = StratifiedKFold(n_splits=int(1/val_split), shuffle=True,
                             random_state=random_seed)
        
        # Get first fold as validation
        train_idx, val_idx = next(skf.split(np.zeros(len(labels)), labels))
        
        return train_idx.tolist(), val_idx.tolist()
    
    def train_dataloader(self):
        dataset = TimeSeriesBlockDataset(
            self.train_blocks, self.train_labels, augment=self.augment
        )
        return DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, collate_fn=collate_fn,
            pin_memory=True
        )
    
    def val_dataloader(self):
        dataset = TimeSeriesBlockDataset(
            self.val_blocks, self.val_labels, augment=False
        )
        return DataLoader(
            dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, collate_fn=collate_fn,
            pin_memory=True
        )
    
    def test_dataloader(self):
        # For test set, use dummy labels
        dummy_labels = [0] * len(self.test_blocks)
        dataset = TimeSeriesBlockDataset(
            self.test_blocks, dummy_labels, augment=False
        )
        return DataLoader(
            dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, collate_fn=collate_fn
        )
    
    def get_class_distribution(self) -> Dict[int, int]:
        """Get distribution of classes in training set"""
        from collections import Counter
        return dict(Counter(self.train_labels))


def get_kfold_splits(blocks: List[np.ndarray], labels: List[int],
                     n_splits: int = 5, random_seed: int = 42
                     ) -> List[Tuple[List[int], List[int]]]:
    """
    Generate stratified k-fold splits for cross-validation
    The train/val folds are made by preserving 
    the percentage of samples for each class as in the original training set.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                         random_state=random_seed)
    
    splits = []
    for train_idx, val_idx in skf.split(np.zeros(len(labels)), labels):
        splits.append((train_idx.tolist(), val_idx.tolist()))
    
    return splits