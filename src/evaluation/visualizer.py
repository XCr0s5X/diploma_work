"""
Visualization utilities for model evaluation and analysis.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config.config import Config


class ModelVisualizer:
    """
    Comprehensive visualization system for model evaluation.
    Follows Single Responsibility Principle.
    """

    def __init__(self,
                 class_names: List[str] = None,
                 results_dir: str = None,
                 style: str = 'seaborn-v0_8',
                 figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize visualizer.

        Args:
            class_names: List of class names
            results_dir: Directory to save plots
            style: Matplotlib style
            figsize: Default figure size
        """
        self.class_names = class_names or Config.CLASS_LABELS
        self.results_dir = Path(results_dir) if results_dir else Config.RESULTS_PATH
        self.results_dir.mkdir(parents=True, exist_ok=True)

        # Set matplotlib style
        try:
            plt.style.use(style)
        except:
            plt.style.use('default')

        self.figsize = figsize

        # Color palettes
        self.color_palette = sns.color_palette("husl", len(self.class_names))
        self.binary_colors = ['#FF6B6B', '#4ECDC4']

    def plot_confusion_matrix(self,
                            y_true: np.ndarray,
                            y_pred: np.ndarray,
                            model_name: str = "Model",
                            normalize: bool = True,
                            save_plot: bool = True) -> plt.Figure:
        """
        Plot confusion matrix.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of the model
            normalize: Whether to normalize the matrix
            save_plot: Whether to save the plot

        Returns:
            Matplotlib figure
        """
        # Calculate confusion matrix
        cm = confusion_matrix(y_true, y_pred)

        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
            title = f'Normalized Confusion Matrix - {model_name}'
        else:
            fmt = 'd'
            title = f'Confusion Matrix - {model_name}'

        # Create plot
        fig, ax = plt.subplots(figsize=self.figsize)

        sns.heatmap(cm,
                   annot=True,
                   fmt=fmt,
                   cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names,
                   ax=ax)

        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)

        plt.tight_layout()

        if save_plot:
            filename = f"{model_name}_confusion_matrix.png"
            filepath = self.results_dir / filename
            fig.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to: {filepath}")

        return fig

    def plot_roc_curves(self,
                       evaluation_results: List[Dict[str, Any]],
                       save_plot: bool = True) -> plt.Figure:
        """
        Plot ROC curves for multiple models.

        Args:
            evaluation_results: List of evaluation results
            save_plot: Whether to save the plot

        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        colors = plt.cm.Set1(np.linspace(0, 1, len(evaluation_results)))

        for i, result in enumerate(evaluation_results):
            y_true = np.array(result['predictions']['y_true'])
            y_pred_proba = np.array(result['predictions']['y_pred_proba'])
            model_name = result['model_name']

            # For binary classification
            if len(self.class_names) == 2:
                fpr, tpr, _ = roc_curve(y_true, y_pred_proba[:, 1])
                auc_score = result['basic_metrics']['auc_score']

                ax.plot(fpr, tpr,
                       color=colors[i],
                       linewidth=2,
                       label=f'{model_name} (AUC = {auc_score:.3f})')
            else:
                # For multiclass, plot micro-average ROC
                from sklearn.preprocessing import label_binarize
                from sklearn.metrics import roc_curve, auc

                y_true_bin = label_binarize(y_true, classes=range(len(self.class_names)))

                # Compute micro-average ROC curve and ROC area
                fpr, tpr, _ = roc_curve(y_true_bin.ravel(), y_pred_proba.ravel())
                roc_auc = auc(fpr, tpr)

                ax.plot(fpr, tpr,
                       color=colors[i],
                       linewidth=2,
                       label=f'{model_name} (micro-avg AUC = {roc_auc:.3f})')

        # Plot diagonal line
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.7)

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curves Comparison', fontsize=16, fontweight='bold')
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_plot:
            filepath = self.results_dir / "roc_curves_comparison.png"
            fig.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"ROC curves saved to: {filepath}")

        return fig

    def plot_precision_recall_curves(self,
                                    evaluation_results: List[Dict[str, Any]],
                                    save_plot: bool = True) -> plt.Figure:
        """
        Plot Precision-Recall curves for multiple models.

        Args:
            evaluation_results: List of evaluation results
            save_plot: Whether to save the plot

        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        colors = plt.cm.Set1(np.linspace(0, 1, len(evaluation_results)))

        for i, result in enumerate(evaluation_results):
            y_true = np.array(result['predictions']['y_true'])
            y_pred_proba = np.array(result['predictions']['y_pred_proba'])
            model_name = result['model_name']

            # For binary classification
            if len(self.class_names) == 2:
                precision, recall, _ = precision_recall_curve(y_true, y_pred_proba[:, 1])
                f1_score = result['basic_metrics']['f1_score']

                ax.plot(recall, precision,
                       color=colors[i],
                       linewidth=2,
                       label=f'{model_name} (F1 = {f1_score:.3f})')

        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title('Precision-Recall Curves Comparison', fontsize=16, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_plot:
            filepath = self.results_dir / "precision_recall_curves.png"
            fig.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Precision-Recall curves saved to: {filepath}")

        return fig

    def plot_training_history(self,
                            history: Dict[str, List[float]],
                            model_name: str = "Model",
                            save_plot: bool = True) -> plt.Figure:
        """
        Plot training history.

        Args:
            history: Training history dictionary
            model_name: Name of the model
            save_plot: Whether to save the plot

        Returns:
            Matplotlib figure
        """
        # Create subplots
        metrics_to_plot = []
        if 'accuracy' in history and 'val_accuracy' in history:
            metrics_to_plot.append(('accuracy', 'val_accuracy', 'Accuracy'))
        if 'loss' in history and 'val_loss' in history:
            metrics_to_plot.append(('loss', 'val_loss', 'Loss'))

        if not metrics_to_plot:
            raise ValueError("No valid metrics found in history")

        fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(6*len(metrics_to_plot), 5))
        if len(metrics_to_plot) == 1:
            axes = [axes]

        epochs = range(1, len(history['loss']) + 1)

        for i, (train_metric, val_metric, title) in enumerate(metrics_to_plot):
            ax = axes[i]

            ax.plot(epochs, history[train_metric], 'b-', label=f'Training {title}', linewidth=2)
            ax.plot(epochs, history[val_metric], 'r-', label=f'Validation {title}', linewidth=2)

            ax.set_title(f'{title} - {model_name}', fontsize=14, fontweight='bold')
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel(title, fontsize=12)
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_plot:
            filename = f"{model_name}_training_history.png"
            filepath = self.results_dir / filename
            fig.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Training history saved to: {filepath}")

        return fig

    def plot_model_comparison(self,
                            comparison_df: pd.DataFrame,
                            save_plot: bool = True) -> plt.Figure:
        """
        Plot model comparison metrics.

        Args:
            comparison_df: DataFrame with model comparison results
            save_plot: Whether to save the plot

        Returns:
            Matplotlib figure
        """
        # Prepare data for plotting
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']
        available_metrics = [m for m in metrics if m in comparison_df.columns]

        if not available_metrics:
            raise ValueError("No valid metrics found in comparison DataFrame")

        # Create radar chart
        fig, ax = plt.subplots(figsize=self.figsize, subplot_kw=dict(projection='polar'))

        # Number of variables
        num_vars = len(available_metrics)

        # Compute angle for each axis
        angles = [n / float(num_vars) * 2 * np.pi for n in range(num_vars)]
        angles += angles[:1]  # Complete the circle

        # Plot for each model
        colors = plt.cm.Set1(np.linspace(0, 1, len(comparison_df)))

        for i, (_, row) in enumerate(comparison_df.iterrows()):
            values = [row[metric] for metric in available_metrics]
            values += values[:1]  # Complete the circle

            ax.plot(angles, values, 'o-', linewidth=2,
                   label=row['Model'], color=colors[i])
            ax.fill(angles, values, alpha=0.25, color=colors[i])

        # Add labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(available_metrics)
        ax.set_ylim(0, 1)
        ax.set_title('Model Performance Comparison', size=16, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)

        plt.tight_layout()

        if save_plot:
            filepath = self.results_dir / "model_comparison_radar.png"
            fig.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Model comparison radar chart saved to: {filepath}")

        return fig

    def create_interactive_dashboard(self,
                                   evaluation_results: List[Dict[str, Any]],
                                   save_html: bool = True) -> go.Figure:
        """
        Create interactive dashboard with Plotly.

        Args:
            evaluation_results: List of evaluation results
            save_html: Whether to save as HTML file

        Returns:
            Plotly figure
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Model Accuracy Comparison', 'Confusion Matrices',
                          'ROC Curves', 'Per-Class Performance'),
            specs=[[{"type": "bar"}, {"type": "heatmap"}],
                   [{"type": "scatter"}, {"type": "bar"}]]
        )

        # 1. Model accuracy comparison
        model_names = [result['model_name'] for result in evaluation_results]
        accuracies = [result['basic_metrics']['accuracy'] for result in evaluation_results]

        fig.add_trace(
            go.Bar(x=model_names, y=accuracies, name='Accuracy',
                   marker_color=px.colors.qualitative.Set1[:len(model_names)]),
            row=1, col=1
        )

        # 2. Confusion matrix for best model (highest accuracy)
        best_result = max(evaluation_results, key=lambda x: x['basic_metrics']['accuracy'])
        cm = np.array(best_result['confusion_matrix'])

        fig.add_trace(
            go.Heatmap(z=cm,
                      x=self.class_names,
                      y=self.class_names,
                      colorscale='Blues',
                      name='Confusion Matrix'),
            row=1, col=2
        )

        # 3. ROC curves
        for i, result in enumerate(evaluation_results):
            y_true = np.array(result['predictions']['y_true'])
            y_pred_proba = np.array(result['predictions']['y_pred_proba'])

            if len(self.class_names) == 2:
                from sklearn.metrics import roc_curve
                fpr, tpr, _ = roc_curve(y_true, y_pred_proba[:, 1])
                auc_score = result['basic_metrics']['auc_score']

                fig.add_trace(
                    go.Scatter(x=fpr, y=tpr,
                             name=f"{result['model_name']} (AUC={auc_score:.3f})",
                             mode='lines'),
                    row=2, col=1
                )

        # Add diagonal line for ROC
        fig.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1],
                     mode='lines',
                     line=dict(dash='dash', color='black'),
                     name='Random',
                     showlegend=False),
            row=2, col=1
        )

        # 4. Per-class performance for best model
        per_class = best_result['per_class_metrics']
        class_names = list(per_class.keys())
        f1_scores = [per_class[class_name]['f1_score'] for class_name in class_names]

        fig.add_trace(
            go.Bar(x=class_names, y=f1_scores,
                   name='F1-Score per Class',
                   marker_color='lightblue'),
            row=2, col=2
        )

        # Update layout
        fig.update_layout(
            title_text="Fruit Disease Detection - Model Evaluation Dashboard",
            title_x=0.5,
            height=800,
            showlegend=True
        )

        # Update axis labels
        fig.update_xaxes(title_text="Models", row=1, col=1)
        fig.update_yaxes(title_text="Accuracy", row=1, col=1)

        fig.update_xaxes(title_text="False Positive Rate", row=2, col=1)
        fig.update_yaxes(title_text="True Positive Rate", row=2, col=1)

        fig.update_xaxes(title_text="Class", row=2, col=2)
        fig.update_yaxes(title_text="F1-Score", row=2, col=2)

        if save_html:
            filepath = self.results_dir / "evaluation_dashboard.html"
            fig.write_html(str(filepath))
            print(f"Interactive dashboard saved to: {filepath}")

        return fig

    def plot_data_distribution(self,
                             data_df: pd.DataFrame,
                             save_plot: bool = True) -> plt.Figure:
        """
        Plot dataset distribution.

        Args:
            data_df: DataFrame with dataset information
            save_plot: Whether to save the plot

        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 1. Distribution by fruit type
        fruit_counts = data_df['fruit_type'].value_counts()
        axes[0, 0].bar(fruit_counts.index, fruit_counts.values,
                      color=self.color_palette[:len(fruit_counts)])
        axes[0, 0].set_title('Distribution by Fruit Type', fontweight='bold')
        axes[0, 0].set_xlabel('Fruit Type')
        axes[0, 0].set_ylabel('Number of Images')
        axes[0, 0].tick_params(axis='x', rotation=45)

        # 2. Distribution by label
        label_counts = data_df['label'].value_counts()
        axes[0, 1].pie(label_counts.values, labels=label_counts.index,
                      autopct='%1.1f%%', colors=self.binary_colors)
        axes[0, 1].set_title('Distribution by Health Status', fontweight='bold')

        # 3. Heatmap of fruit type vs label
        heatmap_data = data_df.groupby(['fruit_type', 'label']).size().unstack(fill_value=0)
        sns.heatmap(heatmap_data, annot=True, fmt='d', cmap='YlOrRd', ax=axes[1, 0])
        axes[1, 0].set_title('Images per Fruit Type and Health Status', fontweight='bold')
        axes[1, 0].set_xlabel('Health Status')
        axes[1, 0].set_ylabel('Fruit Type')

        # 4. Balance ratio per fruit type
        balance_ratios = []
        fruit_types = data_df['fruit_type'].unique()

        for fruit in fruit_types:
            fruit_data = data_df[data_df['fruit_type'] == fruit]
            healthy_count = len(fruit_data[fruit_data['label'] == 'Healthy'])
            rotten_count = len(fruit_data[fruit_data['label'] == 'Rotten'])

            if rotten_count > 0:
                ratio = healthy_count / rotten_count
            else:
                ratio = float('inf')

            balance_ratios.append(ratio)

        axes[1, 1].bar(fruit_types, balance_ratios, color='skyblue')
        axes[1, 1].axhline(y=1, color='red', linestyle='--', alpha=0.7, label='Perfect Balance')
        axes[1, 1].set_title('Class Balance Ratio (Healthy/Rotten)', fontweight='bold')
        axes[1, 1].set_xlabel('Fruit Type')
        axes[1, 1].set_ylabel('Ratio')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].legend()

        plt.tight_layout()

        if save_plot:
            filepath = self.results_dir / "dataset_distribution.png"
            fig.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Dataset distribution plot saved to: {filepath}")

        return fig

    def plot_prediction_samples(self,
                              test_dataset: Any,
                              model: Any,
                              model_name: str = "Model",
                              num_samples: int = 16,
                              save_plot: bool = True) -> plt.Figure:
        """
        Create a grid visualization showing sample predictions with images.

        Args:
            test_dataset: Test dataset
            model: Trained model
            model_name: Name of the model
            num_samples: Number of samples to display
            save_plot: Whether to save the plot

        Returns:
            Matplotlib figure
        """
        import tensorflow as tf

        # Get samples from test dataset
        samples = []
        labels = []
        predictions = []
        probabilities = []

        for batch_images, batch_labels in test_dataset.take(1):
            # Get predictions
            batch_pred = model.predict(batch_images, verbose=0)
            batch_pred_classes = np.argmax(batch_pred, axis=1)
            batch_true_classes = np.argmax(batch_labels.numpy(), axis=1)

            # Take first num_samples
            samples.extend(batch_images[:num_samples])
            labels.extend(batch_true_classes[:num_samples])
            predictions.extend(batch_pred_classes[:num_samples])
            probabilities.extend(batch_pred[:num_samples])

            if len(samples) >= num_samples:
                break

        # Create subplot grid
        cols = 4
        rows = (num_samples + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
        if rows == 1:
            axes = axes.reshape(1, -1)

        # Color mapping for predictions
        colors = {'correct': 'green', 'incorrect': 'red'}

        for i in range(num_samples):
            row = i // cols
            col = i % cols
            ax = axes[row, col]

            if i < len(samples):
                # Display image
                image = samples[i]
                if image.shape[-1] == 1:  # Grayscale
                    ax.imshow(image.squeeze(), cmap='gray')
                else:  # RGB
                    ax.imshow(image)

                # Get prediction info
                true_label = labels[i]
                pred_label = predictions[i]
                confidence = probabilities[i][pred_label]

                # Determine if prediction is correct
                is_correct = true_label == pred_label
                color = colors['correct'] if is_correct else colors['incorrect']

                # Create title with prediction info
                true_class = self.class_names[true_label]
                pred_class = self.class_names[pred_label]
                confidence_pct = confidence * 100

                title = f"True: {true_class}\nPred: {pred_class}\nConf: {confidence_pct:.1f}%"

                ax.set_title(title, fontsize=10, color=color, fontweight='bold')
                ax.axis('off')

                # Add border color based on correctness
                for spine in ax.spines.values():
                    spine.set_edgecolor(color)
                    spine.set_linewidth(3)
            else:
                ax.axis('off')

        # Add overall title
        fig.suptitle(f'{model_name} - Sample Predictions\n'
                    f'Green = Correct, Red = Incorrect',
                    fontsize=16, fontweight='bold')

        plt.tight_layout()

        if save_plot:
            filepath = self.results_dir / f"{model_name.lower()}_prediction_samples.png"
            fig.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Prediction samples plot saved to: {filepath}")

        return fig

    def plot_prediction_matrix(self,
                             test_dataset: Any,
                             model: Any,
                             model_name: str = "Model",
                             samples_per_class: int = 8,
                             save_plot: bool = True) -> plt.Figure:
        """
        Create a matrix showing predictions organized by true class and predicted class.

        Args:
            test_dataset: Test dataset
            model: Trained model
            model_name: Name of the model
            samples_per_class: Number of samples per class combination
            save_plot: Whether to save the plot

        Returns:
            Matplotlib figure
        """
        import tensorflow as tf

        # Collect samples for each class combination
        class_combinations = {}
        for true_class in range(len(self.class_names)):
            for pred_class in range(len(self.class_names)):
                class_combinations[(true_class, pred_class)] = []

        # Get samples from test dataset
        for batch_images, batch_labels in test_dataset:
            batch_pred = model.predict(batch_images, verbose=0)
            batch_pred_classes = np.argmax(batch_pred, axis=1)
            batch_true_classes = np.argmax(batch_labels.numpy(), axis=1)

            for i in range(len(batch_images)):
                true_class = batch_true_classes[i]
                pred_class = batch_pred_classes[i]
                key = (true_class, pred_class)

                if len(class_combinations[key]) < samples_per_class:
                    class_combinations[key].append({
                        'image': batch_images[i],
                        'true_class': true_class,
                        'pred_class': pred_class,
                        'confidence': batch_pred[i][pred_class]
                    })

            # Check if we have enough samples
            if all(len(samples) >= samples_per_class for samples in class_combinations.values()):
                break

        # Create subplot grid
        rows = len(self.class_names)
        cols = len(self.class_names)
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))

        for true_class in range(rows):
            for pred_class in range(cols):
                ax = axes[true_class, pred_class]
                key = (true_class, pred_class)
                samples = class_combinations[key]

                if samples:
                    # Create a grid of images for this combination
                    sub_rows = 2
                    sub_cols = samples_per_class // 2

                    # Create a composite image
                    if len(samples) > 0:
                        # Take the first sample as representative
                        sample = samples[0]
                        image = sample['image']

                        if image.shape[-1] == 1:  # Grayscale
                            ax.imshow(image.squeeze(), cmap='gray')
                        else:  # RGB
                            ax.imshow(image)

                        # Add text overlay
                        true_name = self.class_names[true_class]
                        pred_name = self.class_names[pred_class]
                        confidence = sample['confidence'] * 100

                        # Color based on correctness
                        color = 'green' if true_class == pred_class else 'red'

                        ax.text(0.05, 0.95, f'{true_name} → {pred_name}\n{confidence:.1f}%',
                               transform=ax.transAxes, fontsize=8, fontweight='bold',
                               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                               color=color, verticalalignment='top')

                ax.set_title(f'True: {self.class_names[true_class]}\nPred: {self.class_names[pred_class]}',
                           fontsize=10, fontweight='bold')
                ax.axis('off')

        # Add overall title
        fig.suptitle(f'{model_name} - Prediction Matrix\n'
                    f'Rows: True Class, Columns: Predicted Class',
                    fontsize=16, fontweight='bold')

        plt.tight_layout()

        if save_plot:
            filepath = self.results_dir / f"{model_name.lower()}_prediction_matrix.png"
            fig.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Prediction matrix plot saved to: {filepath}")

        return fig

