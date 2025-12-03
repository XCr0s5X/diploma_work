#!/usr/bin/env python3
"""
Comprehensive test script for fruit disease detection system.
Tests ALL training approaches on small dataset for quick validation.
"""

import os
import sys
import time
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Dict, Any
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

# Add parent directory to path to find config module
sys.path.append(str(Path(__file__).parent))

from config.config import Config


class ComprehensiveTestConfig(Config):
    """Comprehensive test configuration for testing all approaches."""
    DEBUG = True
    BATCH_SIZE = 4  # Small but sufficient batch size
    EPOCHS = 3  # Few epochs but enough to see training progress

    # Use 2 fruit types for better testing
    FRUIT_TYPES = ['Apple', 'Banana']  # Two fruit types

    # Small image size for faster processing
    IMAGE_SIZE = (128, 128)

    # Good splits for testing
    VALIDATION_SPLIT = 0.2
    TEST_SPLIT = 0.15


def calculate_advanced_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_pred_proba: np.ndarray, model_name: str) -> Dict[str, Any]:
    """Calculate advanced metrics for model evaluation."""
    try:
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            roc_auc_score, average_precision_score, matthews_corrcoef,
            cohen_kappa_score, balanced_accuracy_score
        )

        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

        # Advanced metrics
        balanced_acc = balanced_accuracy_score(y_true, y_pred)
        mcc = matthews_corrcoef(y_true, y_pred)
        kappa = cohen_kappa_score(y_true, y_pred)

        # ROC AUC (for binary or multiclass)
        try:
            if len(np.unique(y_true)) == 2:  # Binary classification
                auc_score = roc_auc_score(y_true, y_pred_proba[:, 1])
            else:  # Multiclass
                auc_score = roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average='weighted')
        except:
            auc_score = 0.0

        # Average Precision
        try:
            if len(np.unique(y_true)) == 2:
                avg_precision = average_precision_score(y_true, y_pred_proba[:, 1])
            else:
                # For multiclass, calculate per class and average
                y_true_bin = label_binarize(y_true, classes=range(len(np.unique(y_true))))
                avg_precision = average_precision_score(y_true_bin, y_pred_proba, average='weighted')
        except:
            avg_precision = 0.0

        # Per-class metrics
        per_class_metrics = {}
        unique_classes = np.unique(y_true)
        for class_idx in unique_classes:
            mask = (y_true == class_idx)
            if np.sum(mask) > 0:
                class_precision = precision_score(y_true == class_idx, y_pred == class_idx, zero_division=0)
                class_recall = recall_score(y_true == class_idx, y_pred == class_idx, zero_division=0)
                class_f1 = f1_score(y_true == class_idx, y_pred == class_idx, zero_division=0)

                per_class_metrics[f'class_{class_idx}'] = {
                    'precision': class_precision,
                    'recall': class_recall,
                    'f1_score': class_f1,
                    'support': np.sum(mask)
                }

        return {
            'model_name': model_name,
            'accuracy': accuracy,
            'balanced_accuracy': balanced_acc,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc_score': auc_score,
            'average_precision': avg_precision,
            'matthews_corrcoef': mcc,
            'cohen_kappa': kappa,
            'per_class_metrics': per_class_metrics,
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
        }
    except Exception as e:
        print(f"Error calculating advanced metrics for {model_name}: {e}")
        return {'model_name': model_name, 'error': str(e)}


def create_model_visualizations(y_true: np.ndarray, y_pred: np.ndarray, y_pred_proba: np.ndarray,
                               model_name: str, class_labels: List[str]) -> None:
    """Create comprehensive visualizations for model performance."""
    try:
        # Create results directory
        plots_dir = Path("results/plots")
        plots_dir.mkdir(parents=True, exist_ok=True)

        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

        # 1. Confusion Matrix
        plt.figure(figsize=(10, 8))
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_labels, yticklabels=class_labels)
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(plots_dir / f'{model_name}_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 2. ROC Curve (for binary classification)
        if len(np.unique(y_true)) == 2:
            plt.figure(figsize=(10, 8))
            fpr, tpr, _ = roc_curve(y_true, y_pred_proba[:, 1])
            auc_score = auc(fpr, tpr)

            plt.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC = {auc_score:.3f})')
            plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'ROC Curve - {model_name}')
            plt.legend(loc="lower right")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(plots_dir / f'{model_name}_roc_curve.png', dpi=300, bbox_inches='tight')
            plt.close()

        # 3. Prediction Distribution
        plt.figure(figsize=(12, 8))

        # Plot prediction probabilities for each class
        for class_idx in range(len(class_labels)):
            plt.subplot(2, 2, class_idx + 1)
            mask = (y_true == class_idx)
            if np.sum(mask) > 0:
                correct_probs = y_pred_proba[mask & (y_pred == class_idx), class_idx]
                incorrect_probs = y_pred_proba[mask & (y_pred != class_idx), class_idx]

                if len(correct_probs) > 0:
                    plt.hist(correct_probs, bins=20, alpha=0.7, label='Correct', color='green')
                if len(incorrect_probs) > 0:
                    plt.hist(incorrect_probs, bins=20, alpha=0.7, label='Incorrect', color='red')

                plt.title(f'{class_labels[class_idx]} - Prediction Confidence')
                plt.xlabel('Prediction Probability')
                plt.ylabel('Frequency')
                plt.legend()
                plt.grid(True, alpha=0.3)

        plt.suptitle(f'Prediction Confidence Distribution - {model_name}')
        plt.tight_layout()
        plt.savefig(plots_dir / f'{model_name}_prediction_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 4. Performance Metrics Bar Chart
        from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

        metrics = {
            'Accuracy': accuracy_score(y_true, y_pred),
            'Precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'Recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'F1-Score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }

        plt.figure(figsize=(10, 6))
        bars = plt.bar(metrics.keys(), metrics.values(),
                      color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        plt.title(f'Performance Metrics - {model_name}')
        plt.ylabel('Score')
        plt.ylim(0, 1)

        # Add value labels on bars
        for bar, value in zip(bars, metrics.values()):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')

        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig(plots_dir / f'{model_name}_metrics_bar.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Visualizations created for {model_name}")

    except Exception as e:
        print(f"❌ Error creating visualizations for {model_name}: {e}")


def create_comparison_plots(results: List[Dict[str, Any]]) -> None:
    """Create comparison plots for all models."""
    try:
        plots_dir = Path("results/plots")
        plots_dir.mkdir(parents=True, exist_ok=True)

        successful_results = [r for r in results if r['status'] == 'success' and 'advanced_metrics' in r]

        if not successful_results:
            return

        # Extract metrics for comparison
        models = [r['model_name'] for r in successful_results]
        accuracies = [r['advanced_metrics']['accuracy'] for r in successful_results]
        f1_scores = [r['advanced_metrics']['f1_score'] for r in successful_results]
        auc_scores = [r['advanced_metrics']['auc_score'] for r in successful_results]
        times = [r['time'] for r in successful_results]

        # 1. Performance Comparison
        plt.figure(figsize=(15, 10))

        # Accuracy comparison
        plt.subplot(2, 2, 1)
        bars = plt.bar(models, accuracies, color='skyblue', alpha=0.8)
        plt.title('Model Accuracy Comparison')
        plt.ylabel('Accuracy')
        plt.xticks(rotation=45)
        plt.ylim(0, 1)
        for i, (bar, acc) in enumerate(zip(bars, accuracies)):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom')

        # F1-Score comparison
        plt.subplot(2, 2, 2)
        bars = plt.bar(models, f1_scores, color='lightgreen', alpha=0.8)
        plt.title('Model F1-Score Comparison')
        plt.ylabel('F1-Score')
        plt.xticks(rotation=45)
        plt.ylim(0, 1)
        for i, (bar, f1) in enumerate(zip(bars, f1_scores)):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{f1:.3f}', ha='center', va='bottom')

        # AUC comparison
        plt.subplot(2, 2, 3)
        bars = plt.bar(models, auc_scores, color='salmon', alpha=0.8)
        plt.title('Model AUC Score Comparison')
        plt.ylabel('AUC Score')
        plt.xticks(rotation=45)
        plt.ylim(0, 1)
        for i, (bar, auc_val) in enumerate(zip(bars, auc_scores)):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{auc_val:.3f}', ha='center', va='bottom')

        # Training time comparison
        plt.subplot(2, 2, 4)
        bars = plt.bar(models, times, color='orange', alpha=0.8)
        plt.title('Training Time Comparison')
        plt.ylabel('Time (seconds)')
        plt.xticks(rotation=45)
        for i, (bar, time_val) in enumerate(zip(bars, times)):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                    f'{time_val:.0f}s', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(plots_dir / 'models_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 2. Performance vs Time scatter plot
        plt.figure(figsize=(12, 8))
        plt.scatter(times, accuracies, s=100, alpha=0.7, c=range(len(models)), cmap='viridis')

        for i, model in enumerate(models):
            plt.annotate(model, (times[i], accuracies[i]),
                        xytext=(5, 5), textcoords='offset points', fontsize=10)

        plt.xlabel('Training Time (seconds)')
        plt.ylabel('Accuracy')
        plt.title('Model Performance vs Training Time')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plots_dir / 'performance_vs_time.png', dpi=300, bbox_inches='tight')
        plt.close()

        print("✅ Comparison plots created successfully!")

    except Exception as e:
        print(f"❌ Error creating comparison plots: {e}")


def test_single_model(system, model_name: str, optimization_approaches: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Test a single model approach."""
    print(f"\n{'='*20} TESTING {model_name.upper()} {'='*20}")
    start_time = time.time()

    try:
        # Create single model system
        single_system = system.__class__(
            config_type='development',
            fruit_types=system.config.FRUIT_TYPES,
            models_to_train=[model_name]
        )
        single_system.config = system.config
        single_system.train_dataset = system.train_dataset
        single_system.val_dataset = system.val_dataset
        single_system.test_dataset = system.test_dataset
        single_system.class_weights = system.class_weights
        single_system.evaluator = system.evaluator
        single_system.visualizer = system.visualizer

        # Test model creation
        models = single_system.create_models()
        if not models:
            return {"status": "failed", "error": "Model creation failed", "time": 0}

        model = models[0]

        # Try different optimization approaches for CNN
        if model_name == 'cnn':
            # Test different optimizers for CNN
            opt_approach = optimization_approaches[0]  # Default: adam
        else:
            # Use standard optimizer for other models
            opt_approach = {'optimizer': 'adam', 'lr': 0.001}

        model.compile_model(
            optimizer=opt_approach['optimizer'],
            learning_rate=opt_approach['lr'],
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        # Test training for a few steps with callbacks
        print(f"Training {model_name} for {system.config.EPOCHS} epochs...")

        import tensorflow as tf
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=2,
                restore_best_weights=True,
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=1,
                min_lr=1e-7,
                verbose=1
            )
        ]

        history = model.train(
            train_data=system.train_dataset,
            validation_data=system.val_dataset,
            epochs=system.config.EPOCHS,
            callbacks=callbacks
        )

        # Test evaluation with detailed metrics
        print(f"Evaluating {model_name}...")
        eval_results = model.evaluate(system.test_dataset)

        # Get detailed predictions for advanced metrics
        print(f"Getting detailed predictions for {model_name}...")
        all_predictions = []
        all_labels = []

        for batch_images, batch_labels in system.test_dataset:
            batch_pred = model.model.predict(batch_images, verbose=0)
            all_predictions.extend(batch_pred)
            all_labels.extend(batch_labels.numpy())

        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)

        # Convert one-hot to class indices
        y_true = np.argmax(all_labels, axis=1)
        y_pred = np.argmax(all_predictions, axis=1)
        y_pred_proba = all_predictions

        # Calculate advanced metrics
        advanced_metrics = calculate_advanced_metrics(y_true, y_pred, y_pred_proba, model_name)

        # Create visualizations
        create_model_visualizations(y_true, y_pred, y_pred_proba, model_name, system.config.CLASS_LABELS)

        # Create prediction visualizations with images
        print(f"Creating prediction visualizations for {model_name}...")
        try:
            # Create sample predictions grid
            system.visualizer.plot_prediction_samples(
                test_dataset=system.test_dataset,
                model=model.model,
                model_name=model_name,
                num_samples=16,
                save_plot=True
            )

            # Create prediction matrix
            system.visualizer.plot_prediction_matrix(
                test_dataset=system.test_dataset,
                model=model.model,
                model_name=model_name,
                samples_per_class=4,
                save_plot=True
            )
            print(f"Prediction visualizations created for {model_name}")
        except Exception as e:
            print(f"Warning: Could not create prediction visualizations for {model_name}: {e}")

        # Test prediction on sample
        sample_batch = next(iter(system.test_dataset))
        predictions = model.model.predict(sample_batch[0], verbose=0)

        end_time = time.time()
        duration = end_time - start_time

        result = {
            "status": "success",
            "model_name": model_name,
            "time": duration,
            "final_accuracy": eval_results.get('accuracy', 0.0),
            "final_loss": eval_results.get('loss', 0.0),
            "optimizer": opt_approach.get('optimizer', 'unknown'),
            "learning_rate": opt_approach.get('lr', 0.0),
            "training_history": {
                "epochs": len(history.history['loss']),
                "final_train_acc": history.history['accuracy'][-1] if 'accuracy' in history.history else 0.0,
                "final_val_acc": history.history['val_accuracy'][-1] if 'val_accuracy' in history.history else 0.0,
                "best_val_acc": max(history.history['val_accuracy']) if 'val_accuracy' in history.history else 0.0,
                "min_val_loss": min(history.history['val_loss']) if 'val_loss' in history.history else 0.0,
                "training_loss": history.history['loss'],
                "validation_loss": history.history['val_loss'],
                "training_accuracy": history.history['accuracy'],
                "validation_accuracy": history.history['val_accuracy']
            },
            "prediction_shape": str(predictions.shape),
            "model_params": model.get_trainable_parameters() if hasattr(model, 'get_trainable_parameters') else 0,
            "advanced_metrics": advanced_metrics
        }

        print(f"{model_name} completed successfully!")
        print(f"   Final accuracy: {result['final_accuracy']:.4f}")
        print(f"   Advanced metrics:")
        if 'advanced_metrics' in result and 'error' not in result['advanced_metrics']:
            adv_metrics = result['advanced_metrics']
            print(f"     - Balanced Accuracy: {adv_metrics.get('balanced_accuracy', 0):.4f}")
            print(f"     - F1-Score: {adv_metrics.get('f1_score', 0):.4f}")
            print(f"     - AUC Score: {adv_metrics.get('auc_score', 0):.4f}")
            print(f"     - Cohen's Kappa: {adv_metrics.get('cohen_kappa', 0):.4f}")
            print(f"     - Matthews Correlation: {adv_metrics.get('matthews_corrcoef', 0):.4f}")
        print(f"   Time: {duration:.2f}s")

        return result

    except Exception as e:
        end_time = time.time()
        duration = end_time - start_time

        print(f"{model_name} failed: {str(e)}")
        return {
            "status": "failed",
            "model_name": model_name,
            "error": str(e),
            "time": duration
        }


def main():
    """Run comprehensive test with all training approaches."""
    print("="*80)
    print("COMPREHENSIVE TEST - ALL TRAINING APPROACHES")
    print("="*80)
    print("Configuration:")
    print(f"- Fruit types: {ComprehensiveTestConfig.FRUIT_TYPES}")
    print(f"- Batch size: {ComprehensiveTestConfig.BATCH_SIZE}")
    print(f"- Epochs: {ComprehensiveTestConfig.EPOCHS}")
    print(f"- Image size: {ComprehensiveTestConfig.IMAGE_SIZE}")
    print("="*80)

    # All available model types to test
    models_to_test = [
        'cnn',
        'improved_cnn',
        'resnet50',
        'efficientnetb0',
        'vgg16',
        'mobilenetv2',
        'inceptionv3'
    ]

    # Different optimization approaches to test
    optimization_approaches = [
        {'name': 'adam', 'optimizer': 'adam', 'lr': 0.001},
        {'name': 'sgd', 'optimizer': 'sgd', 'lr': 0.01},
        {'name': 'adam_low_lr', 'optimizer': 'adam', 'lr': 0.0001}
    ]

    start_time = time.time()
    results = []

    try:
        # Import here to avoid issues if modules don't exist
        from src.main import FruitDiseaseDetectionSystem

        print(f"\nTesting {len(models_to_test)} different approaches:")
        for model in models_to_test:
            print(f"  - {model}")

        # Initialize base system
        print(f"\n{'='*20} PREPARING DATA {'='*20}")
        system = FruitDiseaseDetectionSystem(
            config_type='development',
            fruit_types=ComprehensiveTestConfig.FRUIT_TYPES,
            models_to_train=['cnn']  # Start with one
        )

        # Override config
        system.config = ComprehensiveTestConfig()
        system.config.create_directories()

        print(f"Expected dataset size: ~{len(ComprehensiveTestConfig.FRUIT_TYPES) * 2} classes")

        # Load and prepare data once
        system.load_and_prepare_data()
        print("Data preparation completed!")

        # Test each model approach
        for model_name in models_to_test:
            result = test_single_model(system, model_name, optimization_approaches)
            results.append(result)

        # Create comparison plots
        print(f"\n{'='*20} CREATING COMPARISON PLOTS {'='*20}")
        create_comparison_plots(results)

        # Summary
        print(f"\n{'='*80}")
        print("COMPREHENSIVE TEST RESULTS SUMMARY")
        print(f"{'='*80}")

        successful_models = [r for r in results if r['status'] == 'success']
        failed_models = [r for r in results if r['status'] == 'failed']

        print(f"✅ Successful models: {len(successful_models)}/{len(results)}")
        print(f"❌ Failed models: {len(failed_models)}/{len(results)}")

        if successful_models:
            print(f"\n{'Model':<15} {'Accuracy':<10} {'F1-Score':<10} {'AUC':<8} {'Time (s)':<10} {'Params':<12}")
            print("-" * 85)
            for result in successful_models:
                params = result.get('model_params', 0)
                params_str = f"{params//1000}K" if params > 0 else "N/A"

                # Get advanced metrics if available
                adv_metrics = result.get('advanced_metrics', {})
                f1_score = adv_metrics.get('f1_score', result['final_accuracy'])
                auc_score = adv_metrics.get('auc_score', 0.0)

                print(f"{result['model_name']:<15} {result['final_accuracy']:<10.4f} {f1_score:<10.4f} {auc_score:<8.4f} {result['time']:<10.1f} {params_str:<12}")

            # Print detailed advanced metrics table
            print(f"\n{'='*85}")
            print("DETAILED ADVANCED METRICS")
            print(f"{'='*85}")
            print(f"{'Model':<15} {'Bal.Acc':<8} {'Precision':<10} {'Recall':<8} {'Kappa':<8} {'MCC':<8}")
            print("-" * 85)
            for result in successful_models:
                adv_metrics = result.get('advanced_metrics', {})
                if 'error' not in adv_metrics:
                    bal_acc = adv_metrics.get('balanced_accuracy', 0.0)
                    precision = adv_metrics.get('precision', 0.0)
                    recall = adv_metrics.get('recall', 0.0)
                    kappa = adv_metrics.get('cohen_kappa', 0.0)
                    mcc = adv_metrics.get('matthews_corrcoef', 0.0)

                    print(f"{result['model_name']:<15} {bal_acc:<8.4f} {precision:<10.4f} {recall:<8.4f} {kappa:<8.4f} {mcc:<8.4f}")
                else:
                    print(f"{result['model_name']:<15} {'N/A':<8} {'N/A':<10} {'N/A':<8} {'N/A':<8} {'N/A':<8}")

        if failed_models:
            print(f"\nFailed models:")
            for result in failed_models:
                print(f"❌ {result['model_name']}: {result.get('error', 'Unknown error')}")

        if successful_models:
            # Find best model
            best_model = max(successful_models, key=lambda x: x['final_accuracy'])
            print(f"\n🏆 Best performing model: {best_model['model_name']}")
            print(f"   Accuracy: {best_model['final_accuracy']:.4f}")
            print(f"   Time: {best_model['time']:.2f}s")

        end_time = time.time()
        total_duration = end_time - start_time

        print(f"\n{'='*80}")
        print("COMPREHENSIVE TEST COMPLETED!")
        print(f"{'='*80}")
        print(f"Total time: {total_duration:.2f} seconds")
        print(f"Average time per model: {total_duration/len(models_to_test):.2f} seconds")

        # Save results
        import json
        import numpy as np

        class NumpyEncoder(json.JSONEncoder):
            """Custom JSON encoder to handle numpy types."""
            def default(self, obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return super(NumpyEncoder, self).default(obj)

        results_file = Path("comprehensive_test_results.json")
        with open(results_file, 'w') as f:
            json.dump({
                'config': {
                    'fruit_types': ComprehensiveTestConfig.FRUIT_TYPES,
                    'batch_size': ComprehensiveTestConfig.BATCH_SIZE,
                    'epochs': ComprehensiveTestConfig.EPOCHS,
                    'image_size': ComprehensiveTestConfig.IMAGE_SIZE
                },
                'results': results,
                'summary': {
                    'total_models': len(results),
                    'successful_models': len(successful_models),
                    'failed_models': len(failed_models),
                    'total_time': total_duration,
                    'best_model': best_model['model_name'] if successful_models else None
                }
            }, f, indent=2, cls=NumpyEncoder)

        print(f"Results saved to: {results_file}")

        return len(successful_models) > 0

    except Exception as e:
        end_time = time.time()
        duration = end_time - start_time

        print(f"\nComprehensive test failed after {duration:.2f} seconds")
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
