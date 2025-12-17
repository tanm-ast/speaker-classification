"""
Custom metrics and evaluation utilities for speaker classification
"""

import torch
import numpy as np
from typing import Dict, List, Tuple
from sklearn.metrics import (
    accuracy_score, 
    f1_score, 
    precision_score, 
    recall_score,
    confusion_matrix,
    classification_report
)


def compute_per_class_accuracy(predictions: torch.Tensor, 
                               labels: torch.Tensor,
                               num_classes: int = 9) -> Dict[int, float]:
    """
    Compute accuracy for each class
    
    Args:
        predictions: (N,) predicted labels
        labels: (N,) true labels
        num_classes: Number of classes
        
    Returns:
        Dictionary mapping class_id to accuracy
    """
    predictions = predictions.cpu().numpy()
    labels = labels.cpu().numpy()
    
    per_class_acc = {}
    
    for class_id in range(num_classes):
        mask = labels == class_id
        if mask.sum() > 0:
            class_acc = (predictions[mask] == labels[mask]).mean()
            per_class_acc[class_id] = float(class_acc)
        else:
            per_class_acc[class_id] = 0.0
    
    return per_class_acc


def compute_worst_class_accuracy(predictions: torch.Tensor,
                                 labels: torch.Tensor,
                                 num_classes: int = 9) -> Tuple[float, int]:
    """
    Compute worst performing class accuracy
    
    Args:
        predictions: (N,) predicted labels
        labels: (N,) true labels
        num_classes: Number of classes
        
    Returns:
        worst_accuracy: Accuracy of worst class
        worst_class_id: ID of worst performing class
    """
    per_class_acc = compute_per_class_accuracy(predictions, labels, num_classes)
    
    # Find worst
    worst_class_id = min(per_class_acc.keys(), key=lambda k: per_class_acc[k])
    worst_accuracy = per_class_acc[worst_class_id]
    
    return worst_accuracy, worst_class_id


def compute_all_metrics(predictions: torch.Tensor,
                       labels: torch.Tensor,
                       num_classes: int = 9) -> Dict[str, float]:
    """
    Compute comprehensive metrics
    
    Args:
        predictions: (N,) predicted labels
        labels: (N,) true labels
        num_classes: Number of classes
        
    Returns:
        Dictionary with all metrics
    """
    predictions = predictions.cpu().numpy()
    labels = labels.cpu().numpy()
    
    metrics = {
        'accuracy': accuracy_score(labels, predictions),
        'f1_macro': f1_score(labels, predictions, average='macro'),
        'f1_weighted': f1_score(labels, predictions, average='weighted'),
        'precision_macro': precision_score(labels, predictions, average='macro', zero_division=0),
        'recall_macro': recall_score(labels, predictions, average='macro', zero_division=0),
    }
    
    # Per-class metrics
    per_class_acc = compute_per_class_accuracy(
        torch.from_numpy(predictions), 
        torch.from_numpy(labels), 
        num_classes
    )
    
    # Add per-class accuracies
    for class_id, acc in per_class_acc.items():
        metrics[f'acc_class_{class_id}'] = acc
    
    # Worst class
    worst_acc, worst_id = compute_worst_class_accuracy(
        torch.from_numpy(predictions),
        torch.from_numpy(labels),
        num_classes
    )
    metrics['worst_class_accuracy'] = worst_acc
    metrics['worst_class_id'] = float(worst_id)
    
    return metrics


def print_classification_report(predictions: torch.Tensor,
                               labels: torch.Tensor,
                               class_names: List[str] = None):
    """
    Print detailed classification report
    
    Args:
        predictions: (N,) predicted labels
        labels: (N,) true labels
        class_names: Optional list of class names
    """
    predictions = predictions.cpu().numpy()
    labels = labels.cpu().numpy()
    
    if class_names is None:
        class_names = [f"Speaker {i}" for i in range(9)]
    
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    
    report = classification_report(
        labels, 
        predictions, 
        target_names=class_names,
        digits=4
    )
    print(report)
    
    # Confusion matrix
    cm = confusion_matrix(labels, predictions)
    print("\nConfusion Matrix:")
    print(cm)
    
    print("="*60 + "\n")


def compute_balanced_accuracy(predictions: torch.Tensor,
                              labels: torch.Tensor,
                              num_classes: int = 9) -> float:
    """
    Compute balanced accuracy (average of per-class accuracies)
    
    This is useful for imbalanced datasets
    
    Args:
        predictions: (N,) predicted labels
        labels: (N,) true labels
        num_classes: Number of classes
        
    Returns:
        Balanced accuracy
    """
    per_class_acc = compute_per_class_accuracy(predictions, labels, num_classes)
    return np.mean(list(per_class_acc.values()))


def get_confusion_pairs(predictions: torch.Tensor,
                       labels: torch.Tensor,
                       top_k: int = 5) -> List[Tuple[int, int, int]]:
    """
    Find most commonly confused class pairs
    
    Args:
        predictions: (N,) predicted labels
        labels: (N,) true labels
        top_k: Number of top confusions to return
        
    Returns:
        List of (true_class, predicted_class, count) tuples
    """
    predictions = predictions.cpu().numpy()
    labels = labels.cpu().numpy()
    
    cm = confusion_matrix(labels, predictions)
    
    # Zero out diagonal (correct predictions)
    np.fill_diagonal(cm, 0)
    
    # Find top confusions
    confusions = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                confusions.append((i, j, cm[i, j]))
    
    # Sort by count
    confusions.sort(key=lambda x: x[2], reverse=True)
    
    return confusions[:top_k]


def analyze_predictions(predictions: torch.Tensor,
                       labels: torch.Tensor,
                       num_classes: int = 9) -> Dict:
    """
    Comprehensive analysis of predictions
    
    Args:
        predictions: (N,) predicted labels
        labels: (N,) true labels
        num_classes: Number of classes
        
    Returns:
        Dictionary with analysis results
    """
    analysis = {}
    
    # Basic metrics
    metrics = compute_all_metrics(predictions, labels, num_classes)
    analysis['metrics'] = metrics
    
    # Per-class analysis
    per_class_acc = compute_per_class_accuracy(predictions, labels, num_classes)
    analysis['per_class_accuracy'] = per_class_acc
    
    # Worst and best classes
    worst_class = min(per_class_acc.keys(), key=lambda k: per_class_acc[k])
    best_class = max(per_class_acc.keys(), key=lambda k: per_class_acc[k])
    
    analysis['worst_class'] = {
        'class_id': worst_class,
        'accuracy': per_class_acc[worst_class]
    }
    analysis['best_class'] = {
        'class_id': best_class,
        'accuracy': per_class_acc[best_class]
    }
    
    # Common confusions
    confusions = get_confusion_pairs(predictions, labels, top_k=5)
    analysis['top_confusions'] = [
        {
            'true_class': true_cls,
            'predicted_class': pred_cls,
            'count': count
        }
        for true_cls, pred_cls, count in confusions
    ]
    
    # Prediction distribution
    pred_counts = np.bincount(predictions.cpu().numpy(), minlength=num_classes)
    label_counts = np.bincount(labels.cpu().numpy(), minlength=num_classes)
    
    analysis['prediction_distribution'] = {
        'predicted': pred_counts.tolist(),
        'actual': label_counts.tolist()
    }
    
    return analysis


def print_analysis(analysis: Dict):
    """
    Pretty print analysis results
    
    Args:
        analysis: Output from analyze_predictions
    """
    print("\n" + "="*60)
    print("PREDICTION ANALYSIS")
    print("="*60)
    
    # Overall metrics
    metrics = analysis['metrics']
    print("\nOverall Metrics:")
    print(f"  Accuracy:       {metrics['accuracy']:.4f}")
    print(f"  F1 (macro):     {metrics['f1_macro']:.4f}")
    print(f"  F1 (weighted):  {metrics['f1_weighted']:.4f}")
    print(f"  Precision:      {metrics['precision_macro']:.4f}")
    print(f"  Recall:         {metrics['recall_macro']:.4f}")
    
    # Worst/Best classes
    print(f"\nWorst Class:")
    worst = analysis['worst_class']
    print(f"  Speaker {worst['class_id']}: {worst['accuracy']:.4f}")
    
    print(f"\nBest Class:")
    best = analysis['best_class']
    print(f"  Speaker {best['class_id']}: {best['accuracy']:.4f}")
    
    # Per-class accuracies
    print("\nPer-Class Accuracy:")
    per_class = analysis['per_class_accuracy']
    for class_id in sorted(per_class.keys()):
        print(f"  Speaker {class_id}: {per_class[class_id]:.4f}")
    
    # Top confusions
    print("\nMost Common Confusions:")
    for conf in analysis['top_confusions']:
        print(f"  Speaker {conf['true_class']} → Speaker {conf['predicted_class']}: "
              f"{conf['count']} times")
    
    print("="*60 + "\n")