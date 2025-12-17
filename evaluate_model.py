"""
Validate a trained model on validation and/or test set
Save predictions vs actual labels for manual verification
"""

import argparse
import torch
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import SpeakerDataModule
from src.models.conventional_ml import ConventionalMLModel, EnsembleModel
from src.models.foundation_model_b import FoundationModelClassifier, HybridModel


def evaluate_and_save(model, dataloader, has_labels: bool, split_name: str, 
                     output_dir: str):
    """
    Evaluate model on a dataset and save results
    
    Args:
        model: Trained model
        dataloader: DataLoader for the dataset
        has_labels: Whether dataset has true labels (False for test set)
        split_name: 'validation' or 'test'
        output_dir: Directory to save results
    """
    
    print(f"\nEvaluating on {split_name} set...")
    
    all_predictions = []
    all_labels = []
    all_logits = []
    all_confidences = []
    
    # Get model device
    device = next(model.parameters()).device
    
    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            blocks = batch['blocks'].to(device)
            labels = batch['labels']
            lengths = batch['lengths'].to(device)
            
            # Forward pass
            logits = model(blocks, lengths)
            
            # Get predictions
            preds = torch.argmax(logits, dim=1)
            
            # Get confidence (probability of predicted class)
            probs = torch.softmax(logits, dim=1)
            confidences = probs.gather(1, preds.unsqueeze(1)).squeeze(1)
            
            # Store results
            all_predictions.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            all_logits.append(logits.cpu().numpy())
            all_confidences.extend(confidences.cpu().numpy().tolist())
    
    # Convert to numpy
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    all_logits = np.vstack(all_logits)
    all_confidences = np.array(all_confidences)
    
    print(f"✓ Processed {len(all_predictions)} samples")
    
    # === SAVE RESULTS ===
    
    if has_labels:
        # Full analysis with labels
        results_df = pd.DataFrame({
            'sample_idx': range(len(all_predictions)),
            'true_label': all_labels,
            'predicted_label': all_predictions,
            'correct': all_predictions == all_labels,
            'confidence': all_confidences
        })
        
        # Save predictions vs labels
        csv_path = f"{output_dir}/{split_name}_predictions_vs_labels.csv"
        results_df.to_csv(csv_path, index=False)
        print(f"✓ Saved predictions vs labels: {csv_path}")
        
        # Save misclassified samples
        misclassified = results_df[results_df['correct'] == False].copy()
        misclassified_path = f"{output_dir}/{split_name}_misclassified_samples.csv"
        misclassified.to_csv(misclassified_path, index=False)
        print(f"✓ Saved misclassified samples: {misclassified_path}")
        print(f"  Total misclassified: {len(misclassified)}/{len(results_df)}")
        
        # Per-class results
        per_class_results = []
        for speaker in range(9):
            mask = all_labels == speaker
            if mask.sum() > 0:
                correct = (all_predictions[mask] == all_labels[mask]).sum()
                total = mask.sum()
                accuracy = correct / total
                avg_confidence = all_confidences[mask].mean()
                
                per_class_results.append({
                    'speaker': speaker,
                    'total_samples': total,
                    'correct': correct,
                    'incorrect': total - correct,
                    'accuracy': accuracy,
                    'avg_confidence': avg_confidence
                })
        
        per_class_df = pd.DataFrame(per_class_results)
        per_class_path = f"{output_dir}/{split_name}_per_class_results.csv"
        per_class_df.to_csv(per_class_path, index=False)
        print(f"✓ Saved per-class results: {per_class_path}")
        
        # Confusion matrix
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(all_labels, all_predictions)
        cm_df = pd.DataFrame(
            cm, 
            index=[f'True_{i}' for i in range(9)],
            columns=[f'Pred_{i}' for i in range(9)]
        )
        cm_path = f"{output_dir}/{split_name}_confusion_matrix.csv"
        cm_df.to_csv(cm_path)
        print(f"✓ Saved confusion matrix: {cm_path}")
        
        # Create visualizations
        print("\nCreating visualizations...")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # Plot 1: Confusion Matrix
        ax = axes[0, 0]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=range(9), yticklabels=range(9))
        ax.set_xlabel('Predicted Speaker')
        ax.set_ylabel('True Speaker')
        ax.set_title(f'Confusion Matrix - {split_name.capitalize()}')
        
        # Plot 2: Per-Class Accuracy
        ax = axes[0, 1]
        speakers = per_class_df['speaker'].values
        accuracies = per_class_df['accuracy'].values
        bars = ax.bar(speakers, accuracies, color='steelblue', edgecolor='black')
        
        # Color bars
        for bar, acc in zip(bars, accuracies):
            if acc >= 0.9:
                bar.set_color('green')
            elif acc >= 0.7:
                bar.set_color('orange')
            else:
                bar.set_color('red')
        
        ax.axhline(y=1.0, color='green', linestyle='--', alpha=0.5, label='Perfect')
        ax.axhline(y=0.9, color='orange', linestyle='--', alpha=0.5, label='Good')
        ax.set_xlabel('Speaker')
        ax.set_ylabel('Accuracy')
        ax.set_title(f'Per-Class Accuracy - {split_name.capitalize()}')
        ax.set_xticks(range(9))
        ax.set_ylim([0, 1.05])
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # Plot 3: Confidence Distribution
        ax = axes[1, 0]
        correct_conf = all_confidences[all_predictions == all_labels]
        wrong_conf = all_confidences[all_predictions != all_labels]
        
        ax.hist(correct_conf, bins=20, alpha=0.7, label='Correct', color='green', edgecolor='black')
        if len(wrong_conf) > 0:
            ax.hist(wrong_conf, bins=20, alpha=0.7, label='Incorrect', color='red', edgecolor='black')
        ax.set_xlabel('Confidence (Probability)')
        ax.set_ylabel('Count')
        ax.set_title(f'Prediction Confidence - {split_name.capitalize()}')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # Plot 4: Sample Count per Class
        ax = axes[1, 1]
        sample_counts = per_class_df['total_samples'].values
        ax.bar(speakers, sample_counts, color='steelblue', edgecolor='black')
        ax.set_xlabel('Speaker')
        ax.set_ylabel('Number of Samples')
        ax.set_title(f'Samples per Speaker - {split_name.capitalize()}')
        ax.set_xticks(range(9))
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plot_path = f"{output_dir}/{split_name}_analysis.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved visualizations: {plot_path}")
        plt.close()
        
        # Print summary
        print("\n" + "="*70)
        print(f"{split_name.upper()} SUMMARY")
        print("="*70)
        
        overall_acc = (all_predictions == all_labels).mean()
        print(f"\nOverall Accuracy: {overall_acc:.4f} ({(overall_acc*100):.2f}%)")
        print(f"Correct: {(all_predictions == all_labels).sum()}/{len(all_predictions)}")
        print(f"Incorrect: {(all_predictions != all_labels).sum()}/{len(all_predictions)}")
        
        print("\nPer-Speaker Results:")
        print(per_class_df.to_string(index=False))
        
        print("\nWorst Performing Speaker:")
        worst_idx = per_class_df['accuracy'].idxmin()
        worst = per_class_df.iloc[worst_idx]
        print(f"  Speaker {worst['speaker']}: {worst['accuracy']:.4f} "
              f"({worst['correct']}/{worst['total_samples']} correct)")
        
        print("\nBest Performing Speaker:")
        best_idx = per_class_df['accuracy'].idxmax()
        best = per_class_df.iloc[best_idx]
        print(f"  Speaker {best['speaker']}: {best['accuracy']:.4f} "
              f"({best['correct']}/{best['total_samples']} correct)")
        
        if len(misclassified) > 0:
            print(f"\nMost Common Misclassifications:")
            confusion_pairs = []
            for i in range(9):
                for j in range(9):
                    if i != j:
                        count = ((all_labels == i) & (all_predictions == j)).sum()
                        if count > 0:
                            confusion_pairs.append((i, j, count))
            
            confusion_pairs.sort(key=lambda x: x[2], reverse=True)
            for true_label, pred_label, count in confusion_pairs[:5]:
                print(f"  Speaker {true_label} → {pred_label}: {count} times")
        
        # Manual verification preview
        print("\n" + "="*70)
        print(f"MANUAL VERIFICATION - First 10 Samples ({split_name.capitalize()})")
        print("="*70)
        print("\nIdx | True | Pred | Correct | Confidence")
        print("-" * 50)
        for i in range(min(10, len(results_df))):
            row = results_df.iloc[i]
            status = "✓" if row['correct'] else "✗"
            print(f"{i:3d} | {row['true_label']:4d} | {row['predicted_label']:4d} | "
                  f"{status:7s} | {row['confidence']:.4f}")
        
        print("="*70 + "\n")
        
        return results_df, per_class_df
        
    else:
        # Test set - no labels available, just save predictions
        results_df = pd.DataFrame({
            'sample_idx': range(len(all_predictions)),
            'predicted_label': all_predictions,
            'confidence': all_confidences
        })
        
        csv_path = f"{output_dir}/{split_name}_predictions.csv"
        results_df.to_csv(csv_path, index=False)
        print(f"✓ Saved predictions: {csv_path}")
        
        # Prediction distribution
        print("\n" + "="*70)
        print(f"{split_name.upper()} PREDICTIONS")
        print("="*70)
        print(f"\nTotal samples: {len(results_df)}")
        print("\nPrediction distribution:")
        pred_counts = results_df['predicted_label'].value_counts().sort_index()
        for speaker, count in pred_counts.items():
            print(f"  Speaker {speaker}: {count} predictions ({count/len(results_df)*100:.1f}%)")
        
        print(f"\nAverage confidence: {all_confidences.mean():.4f}")
        print(f"Min confidence: {all_confidences.min():.4f}")
        print(f"Max confidence: {all_confidences.max():.4f}")
        
        # Preview
        print("\n" + "="*70)
        print(f"PREDICTION PREVIEW - First 10 Samples")
        print("="*70)
        print("\nIdx | Pred | Confidence")
        print("-" * 35)
        for i in range(min(10, len(results_df))):
            row = results_df.iloc[i]
            print(f"{i:3d} | {int(row['predicted_label']):4d} | {row['confidence']:.4f}")
        print("="*70 + "\n")
        
        return results_df, None


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate model and save predictions'
    )
    
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )
    
    parser.add_argument(
        '--split',
        type=str,
        choices=['validation', 'test', 'both'],
        default='both',
        help='Which split to evaluate (validation, test, or both)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='outputs/evaluation_results',
        help='Directory to save results'
    )
    
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data',
        help='Directory containing data files'
    )
    
    args = parser.parse_args()
    
    # Verify checkpoint exists
    if not Path(args.checkpoint).exists():
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        return
    
    print("\n" + "="*70)
    print("MODEL EVALUATION - DETAILED ANALYSIS")
    print("="*70)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Split(s): {args.split}")
    print(f"Output: {args.output_dir}")
    print("="*70)
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("\nLoading data...")
    data_module = SpeakerDataModule(
        train_path=f"{args.data_dir}/train.txt",
        test_path=f"{args.data_dir}/test.txt",
        labels_path=f"{args.data_dir}/train_block_labels.txt",
        batch_size=32,
        num_workers=0  # Avoid Windows multiprocessing issues
    )
    data_module.setup()
    
    print(f"✓ Train: {len(data_module.train_blocks)} blocks")
    print(f"✓ Validation: {len(data_module.val_blocks)} blocks")
    print(f"✓ Test: {len(data_module.test_blocks)} blocks")
    
    # Load model
    print("\nLoading model from checkpoint...")
    
    # Determine device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Try different model classes
    model = None
    for model_class in [ConventionalMLModel, EnsembleModel, 
                       FoundationModelClassifier, HybridModel]:
        try:
            model = model_class.load_from_checkpoint(
                args.checkpoint,
                map_location=device
            )
            print(f"✓ Loaded as {model_class.__name__}")
            break
        except Exception as e:
            print(f"  {model_class.__name__}: {e}")
            continue
    
    if model is None:
        raise ValueError("Could not load model from checkpoint")
    
    # Ensure model is on correct device and in eval mode
    model = model.to(device)
    model.eval()
    
    # Evaluate on requested splits
    val_results = None
    test_results = None
    
    if args.split in ['validation', 'both']:
        val_loader = data_module.val_dataloader()
        val_results, val_per_class = evaluate_and_save(
            model, val_loader, 
            has_labels=True,  # Validation has labels
            split_name='validation',
            output_dir=args.output_dir
        )
    
    if args.split in ['test', 'both']:
        test_loader = data_module.test_dataloader()
        test_results, test_per_class = evaluate_and_save(
            model, test_loader,
            has_labels=False,  # Test set has NO labels!
            split_name='test',
            output_dir=args.output_dir
        )
    
    # Final summary
    print("\n" + "="*70)
    print("FILES SAVED")
    print("="*70)
    
    if args.split in ['validation', 'both']:
        print("\nValidation Set:")
        print(f"  • {args.output_dir}/validation_predictions_vs_labels.csv")
        print(f"  • {args.output_dir}/validation_misclassified_samples.csv")
        print(f"  • {args.output_dir}/validation_per_class_results.csv")
        print(f"  • {args.output_dir}/validation_confusion_matrix.csv")
        print(f"  • {args.output_dir}/validation_analysis.png")
    
    if args.split in ['test', 'both']:
        print("\nTest Set:")
        print(f"  • {args.output_dir}/test_predictions.csv")
    
    print("\n" + "="*70)
    print("\n✓ Evaluation complete!")
    
    print("\nNext steps:")
    print("1. Open the CSV files in Excel for manual verification")
    print("2. Check the PNG files for visual analysis")
    if args.split in ['test', 'both']:
        print("3. Submit test_predictions.csv for final evaluation")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()