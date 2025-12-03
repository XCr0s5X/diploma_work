"""
Evaluation metrics and analysis system.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, roc_curve, accuracy_score,
    precision_score, recall_score, f1_score
)
from typing import Dict, List, Tuple, Any, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from config.config import Config


class ModelEvaluator:
    """
    Comprehensive model evaluation system.
    Follows Single Responsibility Principle.
    """

    def __init__(self,
                 class_names: List[str] = None,
                 results_dir: str = None):
        """
        Initialize evaluator.

        Args:
            class_names: List of class names
            results_dir: Directory to save results
        """
        self.class_names = class_names or Config.CLASS_LABELS
        self.results_dir = Path(results_dir) if results_dir else Config.RESULTS_PATH
        self.results_dir.mkdir(parents=True, exist_ok=True)

        # Store evaluation results
        self.evaluation_results = {}

    def evaluate_model(self,
                      model: tf.keras.Model,
                      test_dataset: tf.data.Dataset,
                      model_name: str = "model") -> Dict[str, Any]:
        """
        Comprehensive model evaluation.

        Args:
            model: Trained model
            test_dataset: Test dataset
            model_name: Name of the model

        Returns:
            Dictionary of evaluation metrics
        """
        print(f"Evaluating model: {model_name}")

        # Get predictions and true labels
        y_true, y_pred, y_pred_proba = self._get_predictions(model, test_dataset)

        # Calculate basic metrics
        basic_metrics = self._calculate_basic_metrics(y_true, y_pred, y_pred_proba)

        # Calculate per-class metrics
        per_class_metrics = self._calculate_per_class_metrics(y_true, y_pred)

        # Calculate confusion matrix
        cm = confusion_matrix(y_true, y_pred)

        # Store results
        results = {
            'model_name': model_name,
            'basic_metrics': basic_metrics,
            'per_class_metrics': per_class_metrics,
            'confusion_matrix': cm.tolist(),
            'predictions': {
                'y_true': y_true.tolist(),
                'y_pred': y_pred.tolist(),
                'y_pred_proba': y_pred_proba.tolist()
            }
        }

        self.evaluation_results[model_name] = results

        # Print summary
        self._print_evaluation_summary(results)

        return results

    def _get_predictions(self,
                        model: tf.keras.Model,
                        dataset: tf.data.Dataset) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get predictions from model.

        Args:
            model: Trained model
            dataset: Test dataset

        Returns:
            Tuple of (y_true, y_pred, y_pred_proba)
        """
        y_true_list = []
        y_pred_proba_list = []

        print("Getting predictions...")

        # Iterate through dataset
        for batch_x, batch_y in dataset:
            # Get true labels
            if len(batch_y.shape) > 1:  # One-hot encoded
                batch_y_true = tf.argmax(batch_y, axis=1)
            else:
                batch_y_true = batch_y

            y_true_list.append(batch_y_true.numpy())

            # Get predictions
            batch_pred_proba = model.predict(batch_x, verbose=0)
            y_pred_proba_list.append(batch_pred_proba)

        # Concatenate results
        y_true = np.concatenate(y_true_list)
        y_pred_proba = np.concatenate(y_pred_proba_list)
        y_pred = np.argmax(y_pred_proba, axis=1)

        return y_true, y_pred, y_pred_proba

    def _calculate_basic_metrics(self,
                                y_true: np.ndarray,
                                y_pred: np.ndarray,
                                y_pred_proba: np.ndarray) -> Dict[str, float]:
        """
        Calculate basic evaluation metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Prediction probabilities

        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'f1_score': f1_score(y_true, y_pred, average='weighted'),
            'precision_macro': precision_score(y_true, y_pred, average='macro'),
            'recall_macro': recall_score(y_true, y_pred, average='macro'),
            'f1_score_macro': f1_score(y_true, y_pred, average='macro')
        }

        # Add AUC score for binary classification
        if len(self.class_names) == 2:
            try:
                metrics['auc_score'] = roc_auc_score(y_true, y_pred_proba[:, 1])
            except Exception:
                metrics['auc_score'] = 0.0
        else:
            # Multiclass AUC
            try:
                metrics['auc_score'] = roc_auc_score(
                    y_true, y_pred_proba,
                    multi_class='ovr', average='weighted'
                )
            except Exception:
                metrics['auc_score'] = 0.0

        return metrics

    def _calculate_per_class_metrics(self,
                                   y_true: np.ndarray,
                                   y_pred: np.ndarray) -> Dict[str, Dict[str, float]]:
        """
        Calculate per-class metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels

        Returns:
            Dictionary of per-class metrics
        """
        # Get classification report
        report = classification_report(
            y_true, y_pred,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0
        )

        per_class_metrics = {}

        for class_name in self.class_names:
            if class_name in report:
                per_class_metrics[class_name] = {
                    'precision': report[class_name]['precision'],
                    'recall': report[class_name]['recall'],
                    'f1_score': report[class_name]['f1-score'],
                    'support': report[class_name]['support']
                }

        return per_class_metrics

    def _print_evaluation_summary(self, results: Dict[str, Any]):
        """
        Print evaluation summary.

        Args:
            results: Evaluation results
        """
        print(f"\n{'='*50}")
        print(f"Evaluation Results for {results['model_name']}")
        print(f"{'='*50}")

        metrics = results['basic_metrics']
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision (weighted): {metrics['precision']:.4f}")
        print(f"Recall (weighted): {metrics['recall']:.4f}")
        print(f"F1-Score (weighted): {metrics['f1_score']:.4f}")
        print(f"AUC Score: {metrics['auc_score']:.4f}")

        print(f"\nPer-class metrics:")
        for class_name, class_metrics in results['per_class_metrics'].items():
            print(f"  {class_name}:")
            print(f"    Precision: {class_metrics['precision']:.4f}")
            print(f"    Recall: {class_metrics['recall']:.4f}")
            print(f"    F1-Score: {class_metrics['f1_score']:.4f}")
            print(f"    Support: {class_metrics['support']}")

    def compare_models(self, model_results: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Compare multiple models.

        Args:
            model_results: List of model evaluation results

        Returns:
            DataFrame with comparison results
        """
        comparison_data = []

        for result in model_results:
            model_name = result['model_name']
            metrics = result['basic_metrics']

            comparison_data.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score'],
                'AUC': metrics['auc_score']
            })

        df = pd.DataFrame(comparison_data)
        df = df.sort_values('Accuracy', ascending=False)

        # Save comparison
        comparison_file = self.results_dir / 'model_comparison.csv'
        df.to_csv(comparison_file, index=False)

        print(f"\nModel Comparison:")
        print(df.to_string(index=False))
        print(f"\nComparison saved to: {comparison_file}")

        return df

    def calculate_confidence_intervals(self,
                                     predictions: np.ndarray,
                                     true_labels: np.ndarray,
                                     confidence_level: float = 0.95) -> Dict[str, Tuple[float, float]]:
        """
        Calculate confidence intervals for metrics using bootstrap.

        Args:
            predictions: Model predictions
            true_labels: True labels
            confidence_level: Confidence level for intervals

        Returns:
            Dictionary of metrics with confidence intervals
        """
        from scipy import stats

        n_bootstrap = 1000
        n_samples = len(predictions)

        # Bootstrap sampling
        bootstrap_metrics = {
            'accuracy': [],
            'precision': [],
            'recall': [],
            'f1_score': []
        }

        np.random.seed(42)

        for _ in range(n_bootstrap):
            # Sample with replacement
            indices = np.random.choice(n_samples, n_samples, replace=True)
            y_true_boot = true_labels[indices]
            y_pred_boot = predictions[indices]

            # Calculate metrics
            bootstrap_metrics['accuracy'].append(accuracy_score(y_true_boot, y_pred_boot))
            bootstrap_metrics['precision'].append(precision_score(y_true_boot, y_pred_boot, average='weighted', zero_division=0))
            bootstrap_metrics['recall'].append(recall_score(y_true_boot, y_pred_boot, average='weighted', zero_division=0))
            bootstrap_metrics['f1_score'].append(f1_score(y_true_boot, y_pred_boot, average='weighted', zero_division=0))

        # Calculate confidence intervals
        alpha = 1 - confidence_level
        confidence_intervals = {}

        for metric, values in bootstrap_metrics.items():
            lower = np.percentile(values, 100 * (alpha / 2))
            upper = np.percentile(values, 100 * (1 - alpha / 2))
            confidence_intervals[metric] = (lower, upper)

        return confidence_intervals

    def analyze_errors(self,
                      y_true: np.ndarray,
                      y_pred: np.ndarray,
                      y_pred_proba: np.ndarray,
                      model_name: str = "model") -> Dict[str, Any]:
        """
        Analyze prediction errors.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Prediction probabilities
            model_name: Name of the model

        Returns:
            Error analysis results
        """
        # Find misclassified samples
        misclassified = y_true != y_pred

        if np.sum(misclassified) == 0:
            return {"message": "No misclassified samples found!"}

        # Get prediction confidence for misclassified samples
        misclassified_proba = y_pred_proba[misclassified]
        misclassified_confidence = np.max(misclassified_proba, axis=1)

        # Analyze error patterns
        error_analysis = {
            'total_errors': int(np.sum(misclassified)),
            'error_rate': float(np.mean(misclassified)),
            'avg_confidence_on_errors': float(np.mean(misclassified_confidence)),
            'high_confidence_errors': int(np.sum(misclassified_confidence > 0.8)),
            'low_confidence_errors': int(np.sum(misclassified_confidence < 0.5))
        }

        # Error breakdown by class
        error_by_class = {}
        for i, class_name in enumerate(self.class_names):
            class_mask = y_true == i
            class_errors = misclassified[class_mask]

            if np.sum(class_mask) > 0:
                error_by_class[class_name] = {
                    'total_samples': int(np.sum(class_mask)),
                    'errors': int(np.sum(class_errors)),
                    'error_rate': float(np.mean(class_errors))
                }

        error_analysis['error_by_class'] = error_by_class

        return error_analysis

    def save_evaluation_report(self,
                             model_name: str,
                             results: Dict[str, Any]) -> str:
        """
        Save comprehensive evaluation report.

        Args:
            model_name: Name of the model
            results: Evaluation results

        Returns:
            Path to saved report
        """
        import json

        report_file = self.results_dir / f"{model_name}_evaluation_report.json"

        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for key, value in results.items():
            if isinstance(value, np.ndarray):
                serializable_results[key] = value.tolist()
            elif isinstance(value, dict):
                serializable_results[key] = {}
                for k, v in value.items():
                    if isinstance(v, np.ndarray):
                        serializable_results[key][k] = v.tolist()
                    else:
                        serializable_results[key][k] = v
            else:
                serializable_results[key] = value

        with open(report_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)

        print(f"Evaluation report saved to: {report_file}")
        return str(report_file)

