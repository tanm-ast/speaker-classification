"""
Visualization utilities for speaker classification project
This is the MODULE that visualize.py imports from
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict
import os
import pdb


class DataVisualizer:
    """Visualize time series blocks and patterns"""
    
    def __init__(self, output_dir: str = "outputs/visualizations"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 8)
    
    def plot_sample_blocks(self, blocks: List[np.ndarray], 
                          labels: List[int], n_samples: int = 9):
        """
        Plot a sample time series from each speaker
        """
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        axes = axes.flatten()
        
        # Get one sample per speaker
        unique_labels = sorted(set(labels))
        
        for idx, label in enumerate(unique_labels[:n_samples]):
            # Find first block with this label
            block_idx = labels.index(label)
            block = blocks[block_idx]
            
            ax = axes[idx]
            
            # Plot all 12 coefficients
            for coef_idx in range(block.shape[1]):
                ax.plot(block[:, coef_idx], alpha=0.6, 
                       label=f'C{coef_idx}' if coef_idx < 3 else '')
            
            ax.set_title(f'Speaker {label}', fontsize=12, fontweight='bold')
            ax.set_xlabel('Time Step')
            ax.set_ylabel('LPC Cepstrum Coefficient')
            if idx == 0:
                ax.legend(loc='upper right', fontsize=8)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/sample_blocks.png', dpi=300, 
                   bbox_inches='tight')
        plt.close()
        print(f"Saved sample blocks visualization")
    
    def plot_block_length_distribution(self, blocks: List[np.ndarray], 
                                      labels: List[int]):
        """Plot distribution of block lengths per speaker"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Overall distribution
        lengths = [len(block) for block in blocks]
        ax1.hist(lengths, bins=20, alpha=0.7, edgecolor='black')
        ax1.axvline(np.mean(lengths), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(lengths):.1f}')
        ax1.axvline(np.median(lengths), color='green', linestyle='--',
                   label=f'Median: {np.median(lengths):.1f}')
        ax1.set_xlabel('Block Length (time steps)', fontsize=12)
        ax1.set_ylabel('Count', fontsize=12)
        ax1.set_title('Overall Block Length Distribution', fontsize=14, 
                     fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Per-speaker distribution
        speaker_lengths = {}
        for block, label in zip(blocks, labels):
            if label not in speaker_lengths:
                speaker_lengths[label] = []
            speaker_lengths[label].append(len(block))
        
        positions = []
        data = []
        for label in sorted(speaker_lengths.keys()):
            positions.append(label)
            data.append(speaker_lengths[label])
        
        bp = ax2.boxplot(data, positions=positions, patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
        
        ax2.set_xlabel('Speaker Label', fontsize=12)
        ax2.set_ylabel('Block Length (time steps)', fontsize=12)
        ax2.set_title('Block Length Distribution by Speaker', fontsize=14,
                     fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/block_length_distribution.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved block length distribution")
    
    def plot_coefficient_statistics(self, blocks: List[np.ndarray],
                                    labels: List[int]):
        """Plot statistics of LPC coefficients"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Compute mean and std for each coefficient across all blocks
        all_coeffs = np.vstack(blocks)
        
        # Mean values
        ax = axes[0, 0]
        means = all_coeffs.mean(axis=0)
        ax.bar(range(12), means, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Coefficient Index', fontsize=12)
        ax.set_ylabel('Mean Value', fontsize=12)
        ax.set_title('Mean Values of LPC Coefficients', fontsize=14,
                    fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Standard deviation
        ax = axes[0, 1]
        stds = all_coeffs.std(axis=0)
        ax.bar(range(12), stds, alpha=0.7, color='orange', edgecolor='black')
        ax.set_xlabel('Coefficient Index', fontsize=12)
        ax.set_ylabel('Standard Deviation', fontsize=12)
        ax.set_title('Std Dev of LPC Coefficients', fontsize=14,
                    fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Correlation matrix
        ax = axes[1, 0]
        corr = np.corrcoef(all_coeffs.T)
        im = ax.imshow(corr, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
        ax.set_xlabel('Coefficient Index', fontsize=12)
        ax.set_ylabel('Coefficient Index', fontsize=12)
        ax.set_title('Correlation Matrix of Coefficients', fontsize=14,
                    fontweight='bold')
        plt.colorbar(im, ax=ax)
        
        # Distribution of first coefficient
        ax = axes[1, 1]
        for label in sorted(set(labels)):
            label_blocks = [blocks[i][:, 0] for i, l in enumerate(labels) 
                          if l == label]
            all_vals = np.concatenate(label_blocks)
            ax.hist(all_vals, bins=30, alpha=0.5, label=f'Speaker {label}')
        
        ax.set_xlabel('Coefficient 0 Value', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Distribution of Coefficient 0 by Speaker', fontsize=14,
                    fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/coefficient_statistics.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved coefficient statistics")
    
    def plot_class_distribution(self, labels: List[int]):
        """Plot distribution of speakers in dataset"""
        from collections import Counter
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        counter = Counter(labels)
        speakers = sorted(counter.keys())
        counts = [counter[s] for s in speakers]
        
        bars = ax.bar(speakers, counts, alpha=0.7, edgecolor='black')
        
        # Color bars
        colors = plt.cm.Set3(np.linspace(0, 1, len(speakers)))
        for bar, color in zip(bars, colors):
            bar.set_facecolor(color)
        
        ax.set_xlabel('Speaker Label', fontsize=12)
        ax.set_ylabel('Number of Blocks', fontsize=12)
        ax.set_title('Class Distribution', fontsize=14, fontweight='bold')
        ax.set_xticks(speakers)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add count labels on bars
        for i, (speaker, count) in enumerate(zip(speakers, counts)):
            ax.text(speaker, count + 0.5, str(count), 
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/class_distribution.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved class distribution")
    
    def plot_temporal_patterns(self, blocks: List[np.ndarray],
                              labels: List[int], n_speakers: int = 3):
        """Plot average temporal patterns for selected speakers"""
        fig, axes = plt.subplots(n_speakers, 1, figsize=(12, 4*n_speakers))
        
        if n_speakers == 1:
            axes = [axes]
        
        unique_labels = sorted(set(labels))[:n_speakers]
        
        for idx, label in enumerate(unique_labels):
            ax = axes[idx]
            
            # Get all blocks for this speaker
            speaker_blocks = [blocks[i] for i, l in enumerate(labels) 
                            if l == label]
            
            # Find max length
            max_len = max(len(b) for b in speaker_blocks)
            
            # Interpolate all blocks to max length and average
            interpolated = []
            for block in speaker_blocks:
                # Simple linear interpolation
                old_indices = np.linspace(0, len(block)-1, len(block))
                new_indices = np.linspace(0, len(block)-1, max_len)
                interp_block = np.zeros((max_len, block.shape[1]))
                for coef in range(block.shape[1]):
                    interp_block[:, coef] = np.interp(
                        new_indices, old_indices, block[:, coef]
                    )
                interpolated.append(interp_block)
            
            avg_pattern = np.mean(interpolated, axis=0)
            std_pattern = np.std(interpolated, axis=0)
            
            # Plot mean ± std for first 3 coefficients
            for coef in range(min(3, avg_pattern.shape[1])):
                time = np.arange(len(avg_pattern))
                ax.plot(time, avg_pattern[:, coef], 
                       label=f'Coef {coef}', linewidth=2)
                ax.fill_between(time,
                               avg_pattern[:, coef] - std_pattern[:, coef],
                               avg_pattern[:, coef] + std_pattern[:, coef],
                               alpha=0.2)
            
            ax.set_xlabel('Normalized Time Step', fontsize=11)
            ax.set_ylabel('Coefficient Value', fontsize=11)
            ax.set_title(f'Speaker {label} - Average Temporal Pattern '
                        f'({len(speaker_blocks)} blocks)', 
                        fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/temporal_patterns.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved temporal patterns")
    
    def generate_all_visualizations(self, blocks: List[np.ndarray],
                                   labels: List[int]):
        """Generate all visualization plots"""
        print("\n" + "="*50)
        print("Generating Visualizations")
        print("="*50)
        
        self.plot_sample_blocks(blocks, labels)
        self.plot_block_length_distribution(blocks, labels)
        self.plot_coefficient_statistics(blocks, labels)
        self.plot_class_distribution(labels)
        self.plot_temporal_patterns(blocks, labels)
        
        print("\n✓ All visualizations completed!")
        print(f"  Saved to: {self.output_dir}/")