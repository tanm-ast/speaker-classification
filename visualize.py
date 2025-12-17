"""
Generate visualizations of training data
"""
import numpy as np
import argparse

from collections import Counter

from src.data_loader import SpeakerDataModule
from src.visualization import DataVisualizer

import pdb


def visualize(data_dir: str = 'data', output_dir: str = 'outputs/visualizations'):
    """
    Generate all visualizations for training data
    
    Args:
        data_dir: Directory containing data files
        output_dir: Directory to save visualizations
    """
    
    # print("\n" + "="*60)
    # print("CMT SPEAKER CLASSIFICATION - DATA VISUALIZATION")
    # print("="*60)
    # print(f"Data directory: {data_dir}")
    # print(f"Output directory: {output_dir}")
    # print()
    
    # Load data
    print("Loading data...")
    data_module = SpeakerDataModule(
        train_path=f"{data_dir}/train.txt",
        test_path=f"{data_dir}/test.txt",
        labels_path=f"{data_dir}/train_block_labels.txt",
        batch_size=32
    )
    data_module.setup()
    
    # Combine train and val for full visualization
    all_blocks = data_module.train_blocks + data_module.val_blocks
    all_labels = data_module.train_labels + data_module.val_labels
    
    print(f"Loaded {len(all_blocks)} training blocks")
    print(f"Speakers: {sorted(set(all_labels))}")
    print()
    
    # Print basic statistics
    print("="*60)
    print("DATA STATISTICS")
    print("="*60)
    

    
    lengths = [len(block) for block in all_blocks]
    print(f"Block lengths:")
    print(f"  Min: {min(lengths)} time steps")
    print(f"  Max: {max(lengths)} time steps")
    print(f"  Mean: {np.mean(lengths):.1f} time steps")
    print(f"  Median: {np.median(lengths):.1f} time steps")
    print()
    
    print(f"LPC Coefficients: {all_blocks[0].shape[1]}")
    print()
    
    # Class distribution

    # Dictionary mapping speaker label to utterance count
    class_counts = Counter(all_labels)
    print("Class distribution:")
    for speaker in sorted(class_counts.keys()):
        count = class_counts[speaker]
        pct = count / len(all_labels) * 100
        print(f"  Speaker {speaker}: {count} blocks ({pct:.1f}%)")
    print()
    
    # Check for class imbalance
    max_count = max(class_counts.values())
    min_count = min(class_counts.values())
    imbalance_ratio = max_count / min_count
    print(f"Class imbalance ratio: {imbalance_ratio:.2f}:1")
    if imbalance_ratio > 2:
        print("Significant class imbalance detected!!!")
    print()
    
    
    # Create visualizer
    visualizer = DataVisualizer(output_dir=output_dir)
    
    # Generate all visualizations
    visualizer.generate_all_visualizations(all_blocks, all_labels)
    
    print("\n" + "="*60)
    print("VISUALIZATION COMPLETE")
    print("="*60)
    print(f"All plots saved to: {output_dir}/")
    print("\nGenerated files:")
    print("  - sample_blocks.png")
    print("  - block_length_distribution.png")
    print("  - coefficient_statistics.png")
    print("  - class_distribution.png")
    print("  - temporal_patterns.png")
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Visualize training data'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data',
        help='Directory containing data files'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='outputs/visualizations',
        help='Directory to save visualizations'
    )
    
    args = parser.parse_args()
    
    visualize(args.data_dir, args.output_dir)


if __name__ == '__main__':
    main()