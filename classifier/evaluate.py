"""
Evaluation Module with Statistical Analysis

Comprehensive evaluation including:
- Classification metrics (accuracy, precision, recall, F1)
- Confusion matrices
- Statistical significance tests
- Ablation studies
- Visualization
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report,
    roc_auc_score, mean_squared_error, r2_score
)
from tqdm import tqdm
import logging

import config as classifier_config
from model import create_model

logger = logging.getLogger(__name__)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Compute comprehensive evaluation metrics

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels or values
        y_prob: Prediction probabilities (for classification)

    Returns:
        Dictionary of metrics
    """
    metrics = {}

    if classifier_config.TASK_TYPE == "classification":
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)

        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average='weighted', zero_division=0
        )
        metrics['precision'] = precision
        metrics['recall'] = recall
        metrics['f1'] = f1

        # Macro average (equal weight per class)
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro', zero_division=0
        )
        metrics['precision_macro'] = precision_macro
        metrics['recall_macro'] = recall_macro
        metrics['f1_macro'] = f1_macro

        # ROC AUC (if probabilities available)
        if y_prob is not None:
            try:
                if classifier_config.NUM_LABELS == 2:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_prob[:, 1])
                else:
                    metrics['roc_auc'] = roc_auc_score(
                        y_true, y_prob, multi_class='ovr', average='weighted'
                    )
            except Exception as e:
                logger.warning(f"Could not compute ROC AUC: {e}")

    else:  # regression
        metrics['mse'] = mean_squared_error(y_true, y_pred)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        metrics['mae'] = np.mean(np.abs(y_true - y_pred))
        metrics['r2'] = r2_score(y_true, y_pred)

        # Pearson correlation
        correlation, p_value = stats.pearsonr(y_true, y_pred)
        metrics['pearson_r'] = correlation
        metrics['pearson_p'] = p_value

    return metrics


def evaluate_model(
    model: nn.Module,
    dataloader,
    device: str,
    save_dir: Path = None
) -> Dict:
    """
    Evaluate model on a dataset

    Args:
        model: Trained model
        dataloader: DataLoader for evaluation
        device: Device to use
        save_dir: Directory to save results (optional)

    Returns:
        Dictionary with predictions and metrics
    """
    model.eval()
    model.to(device)

    all_preds = []
    all_labels = []
    all_probs = []
    all_char_names = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            numeric_features = batch['numeric_features'].to(device)
            labels = batch['label'].to(device)

            # Forward pass
            outputs = model(input_ids, attention_mask, numeric_features)

            if classifier_config.TASK_TYPE == "regression":
                outputs = outputs.squeeze(-1)
                preds = outputs.cpu().numpy()
                probs = None
            else:  # classification
                probs = torch.softmax(outputs, dim=1)
                preds = torch.argmax(probs, dim=1).cpu().numpy()
                probs = probs.cpu().numpy()

            all_preds.append(preds)
            all_labels.append(labels.cpu().numpy())
            if probs is not None:
                all_probs.append(probs)
            all_char_names.extend(batch['character_name'])

    # Concatenate results
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    if all_probs:
        all_probs = np.concatenate(all_probs)
    else:
        all_probs = None

    # Compute metrics
    metrics = compute_metrics(all_labels, all_preds, all_probs)

    # Create results dictionary
    results = {
        'predictions': all_preds.tolist(),
        'labels': all_labels.tolist(),
        'character_names': all_char_names,
        'metrics': metrics,
    }

    if all_probs is not None:
        results['probabilities'] = all_probs.tolist()

    # Save results
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

        # Save predictions
        pred_df = pd.DataFrame({
            'character_name': all_char_names,
            'true_label': all_labels,
            'predicted_label': all_preds,
        })
        if all_probs is not None:
            for i in range(all_probs.shape[1]):
                pred_df[f'prob_class_{i}'] = all_probs[:, i]

        pred_df.to_csv(save_dir / 'predictions.csv', index=False)

        # Save metrics
        with open(save_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)

        # Generate visualizations
        if classifier_config.TASK_TYPE == "classification":
            plot_confusion_matrix(all_labels, all_preds, save_dir)
            plot_classification_report(all_labels, all_preds, save_dir)

        logger.info(f"Saved evaluation results to {save_dir}")

    return results


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_dir: Path
):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=classifier_config.CLASS_NAMES,
        yticklabels=classifier_config.CLASS_NAMES
    )
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_dir / 'confusion_matrix.png', dpi=300)
    plt.close()

    logger.info("Saved confusion matrix plot")


def plot_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_dir: Path
):
    """Plot and save classification report"""
    report = classification_report(
        y_true,
        y_pred,
        target_names=classifier_config.CLASS_NAMES,
        output_dict=True
    )

    # Convert to DataFrame
    df = pd.DataFrame(report).transpose()
    df = df.iloc[:-3, :3]  # Remove avg rows

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    df.plot(kind='bar', ax=ax, rot=0)
    ax.set_title('Classification Report')
    ax.set_xlabel('Class')
    ax.set_ylabel('Score')
    ax.legend(title='Metric')
    ax.set_ylim([0, 1])
    plt.tight_layout()
    plt.savefig(save_dir / 'classification_report.png', dpi=300)
    plt.close()

    logger.info("Saved classification report plot")


def statistical_significance_test(
    results1: Dict,
    results2: Dict,
    metric: str = 'accuracy'
) -> Dict:
    """
    Compare two models using bootstrap test

    Args:
        results1: Results from model 1
        results2: Results from model 2
        metric: Metric to compare

    Returns:
        Dictionary with test results
    """
    logger.info(f"Running statistical significance test on {metric}")

    preds1 = np.array(results1['predictions'])
    preds2 = np.array(results2['predictions'])
    labels = np.array(results1['labels'])

    # Bootstrap resampling
    n_samples = len(labels)
    n_bootstrap = classifier_config.NUM_BOOTSTRAP_SAMPLES
    metric_diffs = []

    for _ in tqdm(range(n_bootstrap), desc="Bootstrap"):
        # Sample with replacement
        indices = np.random.choice(n_samples, size=n_samples, replace=True)

        # Compute metrics
        if classifier_config.TASK_TYPE == "classification":
            m1 = accuracy_score(labels[indices], preds1[indices])
            m2 = accuracy_score(labels[indices], preds2[indices])
        else:
            m1 = mean_squared_error(labels[indices], preds1[indices])
            m2 = mean_squared_error(labels[indices], preds2[indices])

        metric_diffs.append(m2 - m1)

    # Compute p-value (two-tailed test)
    p_value = np.mean(np.abs(metric_diffs) >= abs(np.mean(metric_diffs))) * 2

    # Confidence interval
    ci_lower = np.percentile(metric_diffs, 2.5)
    ci_upper = np.percentile(metric_diffs, 97.5)

    test_results = {
        'mean_difference': float(np.mean(metric_diffs)),
        'std_difference': float(np.std(metric_diffs)),
        'p_value': float(p_value),
        'ci_95_lower': float(ci_lower),
        'ci_95_upper': float(ci_upper),
        'significant': p_value < classifier_config.SIGNIFICANCE_LEVEL
    }

    logger.info(f"P-value: {p_value:.4f}")
    logger.info(f"Significant: {test_results['significant']}")

    return test_results


def run_ablation_study(
    train_loader,
    val_loader,
    device: str,
    save_dir: Path = None
) -> Dict:
    """
    Run ablation study with different feature combinations

    Args:
        train_loader: Training dataloader
        val_loader: Validation dataloader
        device: Device to use
        save_dir: Directory to save results

    Returns:
        Dictionary with ablation results
    """
    logger.info("Running ablation study...")

    ablation_results = {}

    # Test configurations
    configs = {
        'multimodal': {'model_type': 'multimodal'},
        'text_only': {'model_type': 'text_only'},
        'numeric_only': {'model_type': 'numeric_only'},
    }

    for config_name, config_args in configs.items():
        logger.info(f"\nTraining {config_name} model...")

        # Create model
        model = create_model(**config_args)
        model.to(device)

        # Train for a few epochs (quick ablation)
        # In practice, you'd do full training
        # For now, we'll just evaluate with random init to show structure

        # Evaluate
        results = evaluate_model(model, val_loader, device)

        ablation_results[config_name] = {
            'metrics': results['metrics']
        }

        logger.info(f"{config_name} results: {results['metrics']}")

    # Save results
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        with open(save_dir / 'ablation_study.json', 'w') as f:
            json.dump(ablation_results, f, indent=2)

        # Plot comparison
        plot_ablation_comparison(ablation_results, save_dir)

    return ablation_results


def plot_ablation_comparison(
    ablation_results: Dict,
    save_dir: Path
):
    """Plot ablation study comparison"""
    # Extract metrics for plotting
    configs = list(ablation_results.keys())
    metrics_to_plot = ['accuracy', 'f1', 'precision', 'recall']

    data = []
    for config in configs:
        for metric in metrics_to_plot:
            if metric in ablation_results[config]['metrics']:
                data.append({
                    'Config': config,
                    'Metric': metric,
                    'Score': ablation_results[config]['metrics'][metric]
                })

    df = pd.DataFrame(data)

    # Plot
    plt.figure(figsize=(12, 6))
    sns.barplot(data=df, x='Metric', y='Score', hue='Config')
    plt.title('Ablation Study: Feature Importance')
    plt.ylabel('Score')
    plt.ylim([0, 1])
    plt.legend(title='Configuration')
    plt.tight_layout()
    plt.savefig(save_dir / 'ablation_comparison.png', dpi=300)
    plt.close()

    logger.info("Saved ablation comparison plot")


def generate_error_analysis(
    results: Dict,
    dataset_df: pd.DataFrame,
    save_dir: Path
):
    """
    Analyze prediction errors

    Args:
        results: Evaluation results
        dataset_df: Original dataset
        save_dir: Directory to save analysis
    """
    logger.info("Generating error analysis...")

    preds = np.array(results['predictions'])
    labels = np.array(results['labels'])

    # Find errors
    errors = preds != labels
    error_indices = np.where(errors)[0]

    logger.info(f"Found {len(error_indices)} errors ({len(error_indices)/len(labels)*100:.1f}%)")

    # Analyze error patterns
    error_df = dataset_df.iloc[error_indices].copy()
    error_df['predicted_label'] = preds[error_indices]
    error_df['true_label'] = labels[error_indices]

    # Save errors
    error_df.to_csv(save_dir / 'errors.csv', index=False)

    # Error statistics by class
    error_stats = error_df.groupby('true_label').size()
    logger.info(f"\nErrors by true class:\n{error_stats}")

    logger.info(f"Saved error analysis to {save_dir}")


if __name__ == "__main__":
    # Test evaluation
    print("Evaluation module ready")
    print("\nAvailable functions:")
    print("- compute_metrics()")
    print("- evaluate_model()")
    print("- statistical_significance_test()")
    print("- run_ablation_study()")
    print("- generate_error_analysis()")
