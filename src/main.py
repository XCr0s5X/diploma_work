"""
Main application for fruit disease detection system.
Demonstrates Facade pattern and coordinates all components.
"""

import os
import sys
import argparse
import tensorflow as tf
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path to find config module
sys.path.append(str(Path(__file__).parent.parent))

from config.config import Config, DevelopmentConfig, ProductionConfig, TestConfig
from .data.data_loader import DataLoader, ImagePathDataset
from .data.preprocessor import ImagePreprocessor, DatasetBuilder
from .models.base_model import ModelFactory
from .models.cnn_model import CNNModel, ImprovedCNNModel
from .models.transfer_learning_model import TransferLearningModel, EnsembleTransferModel
from .training.trainer import ModelTrainer, MultiModelTrainer
from .evaluation.metrics import ModelEvaluator
from .evaluation.visualizer import ModelVisualizer


class FruitDiseaseDetectionSystem:
    """
    Main system class implementing Facade pattern.
    Coordinates all components of the fruit disease detection pipeline.
    """

    def __init__(self,
                 config_type: str = 'development',
                 fruit_types: Optional[List[str]] = None,
                 models_to_train: Optional[List[str]] = None):
        """
        Initialize the detection system.

        Args:
            config_type: Configuration type ('development' or 'production')
            fruit_types: List of fruit types to include
            models_to_train: List of model types to train
        """
        # Set configuration
        if config_type == 'production':
            self.config = ProductionConfig()
        elif config_type == 'test':
            self.config = TestConfig()
        else:
            self.config = DevelopmentConfig()

        # Set random seeds for reproducibility
        tf.random.set_seed(self.config.RANDOM_SEED)
        np.random.seed(self.config.RANDOM_SEED)

        # Initialize components
        self.fruit_types = fruit_types or self.config.FRUIT_TYPES
        self.models_to_train = models_to_train or ['cnn', 'resnet50', 'efficientnetb0']

        # Create necessary directories
        self.config.create_directories()

        # Initialize system components
        self.data_loader = None
        self.preprocessor = None
        self.dataset_builder = None
        self.evaluator = None
        self.visualizer = None

        # Data storage
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.class_weights = None

        # Results storage
        self.training_results = {}
        self.evaluation_results = []

        print(f"Fruit Disease Detection System initialized")
        print(f"Configuration: {config_type}")
        print(f"Fruit types: {len(self.fruit_types)}")
        print(f"Models to train: {self.models_to_train}")

    def load_and_prepare_data(self) -> None:
        """Load and prepare the dataset."""
        print("\n" + "="*50)
        print("LOADING AND PREPARING DATA")
        print("="*50)

        # Initialize data loader
        self.data_loader = DataLoader(
            dataset_path=str(self.config.DATASET_PATH),
            fruit_types=self.fruit_types
        )

        # Create dataframe with all data
        print("Creating dataset dataframe...")
        data_df = self.data_loader.create_dataframe(self.fruit_types)

        # Split data
        print("Splitting data into train/val/test sets...")
        train_df, val_df, test_df = self.data_loader.split_data(
            data_df,
            test_size=self.config.TEST_SPLIT,
            val_size=self.config.VALIDATION_SPLIT
        )

        # Calculate class weights
        self.class_weights = self.data_loader.get_class_weights(train_df)

        # Initialize preprocessor
        self.preprocessor = ImagePreprocessor(
            image_size=self.config.IMAGE_SIZE,
            augmentation_level='medium'
        )

        # Initialize dataset builder
        self.dataset_builder = DatasetBuilder(
            preprocessor=self.preprocessor,
            use_tf_augmentation=True  # Use TensorFlow augmentation for speed
        )

        # Create datasets
        print("Creating TensorFlow datasets...")

        # Training dataset
        train_image_dataset = ImagePathDataset(
            file_paths=train_df['filepath'].tolist(),
            labels=train_df['label'].tolist(),
            class_names=self.config.CLASS_LABELS,
            image_size=self.config.IMAGE_SIZE
        )
        self.train_dataset = train_image_dataset.create_dataset(
            batch_size=self.config.BATCH_SIZE,
            shuffle=True
        )

        # Validation dataset
        val_image_dataset = ImagePathDataset(
            file_paths=val_df['filepath'].tolist(),
            labels=val_df['label'].tolist(),
            class_names=self.config.CLASS_LABELS,
            image_size=self.config.IMAGE_SIZE
        )
        self.val_dataset = val_image_dataset.create_dataset(
            batch_size=self.config.BATCH_SIZE,
            shuffle=False
        )

        # Test dataset
        test_image_dataset = ImagePathDataset(
            file_paths=test_df['filepath'].tolist(),
            labels=test_df['label'].tolist(),
            class_names=self.config.CLASS_LABELS,
            image_size=self.config.IMAGE_SIZE
        )
        self.test_dataset = test_image_dataset.create_dataset(
            batch_size=self.config.BATCH_SIZE,
            shuffle=False
        )

        # Initialize evaluator and visualizer
        self.evaluator = ModelEvaluator(
            class_names=self.config.CLASS_LABELS,
            results_dir=str(self.config.RESULTS_PATH)
        )

        self.visualizer = ModelVisualizer(
            class_names=self.config.CLASS_LABELS,
            results_dir=str(self.config.RESULTS_PATH)
        )

        # Create data distribution plot
        print("Creating data distribution visualization...")
        self.visualizer.plot_data_distribution(data_df, save_plot=True)

        print("Data preparation completed!")

    def create_models(self) -> List[Any]:
        """Create models based on configuration."""
        models = []

        print(f"\nCreating {len(self.models_to_train)} models...")

        for model_type in self.models_to_train:
            try:
                if model_type == 'cnn':
                    model = CNNModel(
                        input_shape=(*self.config.IMAGE_SIZE, 3),
                        num_classes=self.config.NUM_CLASSES
                    )
                elif model_type == 'improved_cnn':
                    model = ImprovedCNNModel(
                        input_shape=(*self.config.IMAGE_SIZE, 3),
                        num_classes=self.config.NUM_CLASSES
                    )
                elif model_type in ['resnet50', 'vgg16', 'inceptionv3', 'efficientnetb0', 'mobilenetv2']:
                    model = TransferLearningModel(
                        backbone=model_type,
                        input_shape=(*self.config.IMAGE_SIZE, 3),
                        num_classes=self.config.NUM_CLASSES,
                        trainable_layers=None  # Start with frozen base
                    )
                elif model_type == 'ensemble':
                    model = EnsembleTransferModel(
                        backbones=['resnet50', 'efficientnetb0'],
                        input_shape=(*self.config.IMAGE_SIZE, 3),
                        num_classes=self.config.NUM_CLASSES
                    )
                else:
                    print(f"Unknown model type: {model_type}")
                    continue

                models.append(model)
                print(f"Created {model_type} model")

            except Exception as e:
                print(f"Error creating {model_type} model: {str(e)}")

        return models

    def train_models(self) -> None:
        """Train all models."""
        print("\n" + "="*50)
        print("TRAINING MODELS")
        print("="*50)

        if self.train_dataset is None:
            raise ValueError("Data must be loaded before training")

        # Create models
        models = self.create_models()

        if not models:
            raise ValueError("No valid models created")

        # Initialize multi-model trainer
        multi_trainer = MultiModelTrainer(models, self.config)

        # Train all models
        self.training_results = multi_trainer.train_all_models(
            train_dataset=self.train_dataset,
            validation_dataset=self.val_dataset,
            epochs=self.config.EPOCHS
        )

        # Get comparison results
        comparison = multi_trainer.compare_models()

        print("\n" + "="*30)
        print("TRAINING SUMMARY")
        print("="*30)
        print(f"Models trained successfully: {comparison['models_trained']}")
        print(f"Models failed: {comparison['models_failed']}")
        print(f"Best model: {comparison['best_model']}")

        # Save training results
        import json
        results_file = self.config.RESULTS_PATH / 'training_results.json'

        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for model_name, result in self.training_results.items():
            if result['status'] == 'success':
                serializable_results[model_name] = {
                    'summary': result['summary'],
                    'status': result['status']
                }
            else:
                serializable_results[model_name] = result

        with open(results_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)

        print(f"Training results saved to: {results_file}")

    def evaluate_models(self) -> None:
        """Evaluate all trained models."""
        print("\n" + "="*50)
        print("EVALUATING MODELS")
        print("="*50)

        if not self.training_results:
            raise ValueError("Models must be trained before evaluation")

        # Load and evaluate each successful model
        for model_name, result in self.training_results.items():
            if result['status'] != 'success':
                print(f"Skipping failed model: {model_name}")
                continue

            try:
                print(f"\nEvaluating {model_name}...")

                # Load the best saved model
                model_path = self.config.MODELS_SAVE_PATH / f"{model_name}_*_best.h5"
                import glob
                model_files = glob.glob(str(model_path))

                if not model_files:
                    print(f"No saved model found for {model_name}")
                    continue

                # Load the most recent model
                model_file = sorted(model_files)[-1]
                model = tf.keras.models.load_model(model_file)

                # Evaluate model
                evaluation_result = self.evaluator.evaluate_model(
                    model=model,
                    test_dataset=self.test_dataset,
                    model_name=model_name
                )

                self.evaluation_results.append(evaluation_result)

                # Save individual evaluation report
                self.evaluator.save_evaluation_report(model_name, evaluation_result)

            except Exception as e:
                print(f"Error evaluating {model_name}: {str(e)}")

        if not self.evaluation_results:
            print("No models were successfully evaluated")
            return

        # Create comparison
        comparison_df = self.evaluator.compare_models(self.evaluation_results)

        print("\nEvaluation completed!")

    def create_visualizations(self) -> None:
        """Create all visualizations."""
        print("\n" + "="*50)
        print("CREATING VISUALIZATIONS")
        print("="*50)

        if not self.evaluation_results:
            print("No evaluation results available for visualization")
            return

        try:
            # 1. Confusion matrices for each model
            for result in self.evaluation_results:
                y_true = np.array(result['predictions']['y_true'])
                y_pred = np.array(result['predictions']['y_pred'])
                model_name = result['model_name']

                self.visualizer.plot_confusion_matrix(
                    y_true=y_true,
                    y_pred=y_pred,
                    model_name=model_name,
                    save_plot=True
                )

            # 2. ROC curves comparison
            if len(self.config.CLASS_LABELS) == 2:  # Binary classification
                self.visualizer.plot_roc_curves(
                    evaluation_results=self.evaluation_results,
                    save_plot=True
                )

                self.visualizer.plot_precision_recall_curves(
                    evaluation_results=self.evaluation_results,
                    save_plot=True
                )

            # 3. Model comparison radar chart
            comparison_df = pd.DataFrame([
                {
                    'Model': result['model_name'],
                    'Accuracy': result['basic_metrics']['accuracy'],
                    'Precision': result['basic_metrics']['precision'],
                    'Recall': result['basic_metrics']['recall'],
                    'F1-Score': result['basic_metrics']['f1_score'],
                    'AUC': result['basic_metrics']['auc_score']
                }
                for result in self.evaluation_results
            ])

            self.visualizer.plot_model_comparison(
                comparison_df=comparison_df,
                save_plot=True
            )

            # 4. Training history plots
            for model_name, result in self.training_results.items():
                if result['status'] == 'success' and 'history' in result:
                    self.visualizer.plot_training_history(
                        history=result['history'],
                        model_name=model_name,
                        save_plot=True
                    )

            # 5. Interactive dashboard
            self.visualizer.create_interactive_dashboard(
                evaluation_results=self.evaluation_results,
                save_html=True
            )

            print("All visualizations created successfully!")

        except Exception as e:
            print(f"Error creating visualizations: {str(e)}")

    def run_complete_pipeline(self) -> Dict[str, Any]:
        """Run the complete detection pipeline."""
        print("Starting complete fruit disease detection pipeline...")

        try:
            # Step 1: Load and prepare data
            self.load_and_prepare_data()

            # Step 2: Train models
            self.train_models()

            # Step 3: Evaluate models
            self.evaluate_models()

            # Step 4: Create visualizations
            self.create_visualizations()

            # Step 5: Generate final report
            final_report = self.generate_final_report()

            print("\n" + "="*50)
            print("PIPELINE COMPLETED SUCCESSFULLY!")
            print("="*50)
            print(f"Results saved in: {self.config.RESULTS_PATH}")
            print(f"Models saved in: {self.config.MODELS_SAVE_PATH}")
            print(f"Logs saved in: {self.config.LOGS_PATH}")

            return final_report

        except Exception as e:
            print(f"Error in pipeline: {str(e)}")
            raise

    def generate_final_report(self) -> Dict[str, Any]:
        """Generate final comprehensive report."""
        report = {
            'system_info': {
                'fruit_types': self.fruit_types,
                'models_trained': list(self.training_results.keys()),
                'config_type': type(self.config).__name__
            },
            'data_info': {
                'image_size': self.config.IMAGE_SIZE,
                'batch_size': self.config.BATCH_SIZE,
                'num_classes': self.config.NUM_CLASSES
            },
            'training_summary': {},
            'evaluation_summary': {},
            'best_model': None
        }

        # Training summary
        successful_training = [
            name for name, result in self.training_results.items()
            if result['status'] == 'success'
        ]

        report['training_summary'] = {
            'total_models': len(self.training_results),
            'successful_models': len(successful_training),
            'failed_models': len(self.training_results) - len(successful_training)
        }

        # Evaluation summary
        if self.evaluation_results:
            best_model = max(self.evaluation_results,
                           key=lambda x: x['basic_metrics']['accuracy'])

            report['best_model'] = {
                'name': best_model['model_name'],
                'accuracy': best_model['basic_metrics']['accuracy'],
                'precision': best_model['basic_metrics']['precision'],
                'recall': best_model['basic_metrics']['recall'],
                'f1_score': best_model['basic_metrics']['f1_score'],
                'auc_score': best_model['basic_metrics']['auc_score']
            }

            report['evaluation_summary'] = {
                'models_evaluated': len(self.evaluation_results),
                'average_accuracy': np.mean([r['basic_metrics']['accuracy'] for r in self.evaluation_results]),
                'best_accuracy': best_model['basic_metrics']['accuracy']
            }

        # Save report
        report_file = self.config.RESULTS_PATH / 'final_report.json'
        import json
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"\nFinal report saved to: {report_file}")

        return report


def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(description='Fruit Disease Detection System')

    parser.add_argument('--config', type=str, default='development',
                       choices=['development', 'production', 'test'],
                       help='Configuration type')

    parser.add_argument('--fruits', type=str, nargs='+',
                       default=None,
                       help='Fruit types to include (default: all)')

    parser.add_argument('--models', type=str, nargs='+',
                       default=['cnn', 'resnet50', 'efficientnetb0'],
                       help='Models to train')

    parser.add_argument('--data-only', action='store_true',
                       help='Only load and analyze data (no training)')

    parser.add_argument('--train-only', action='store_true',
                       help='Only train models (skip evaluation)')

    args = parser.parse_args()

    # Initialize system
    system = FruitDiseaseDetectionSystem(
        config_type=args.config,
        fruit_types=args.fruits,
        models_to_train=args.models
    )

    try:
        if args.data_only:
            system.load_and_prepare_data()
        elif args.train_only:
            system.load_and_prepare_data()
            system.train_models()
        else:
            system.run_complete_pipeline()

    except KeyboardInterrupt:
        print("\nPipeline interrupted by user")
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
