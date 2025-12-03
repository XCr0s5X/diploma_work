"""
Training system with callbacks and monitoring.
Follows Template Method pattern and Observer pattern.
"""

import os
import time
import tensorflow as tf
from tensorflow import keras
from typing import Dict, List, Optional, Any, Callable
import numpy as np
from pathlib import Path
import json

from config.config import Config
from src.models.base_model import BaseModel


class TrainingCallback(keras.callbacks.Callback):
    """
    Custom callback for training monitoring.
    Implements Observer pattern.
    """

    def __init__(self,
                 log_dir: str = None,
                 save_best_only: bool = True,
                 monitor: str = 'val_accuracy',
                 mode: str = 'max'):
        """
        Initialize training callback.

        Args:
            log_dir: Directory to save logs
            save_best_only: Whether to save only best model
            monitor: Metric to monitor
            mode: Mode for monitoring ('min' or 'max')
        """
        super().__init__()
        self.log_dir = Path(log_dir) if log_dir else Config.LOGS_PATH
        self.save_best_only = save_best_only
        self.monitor = monitor
        self.mode = mode

        # Create log directory
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Initialize tracking variables
        self.best_value = float('-inf') if mode == 'max' else float('inf')
        self.training_log = []

    def on_epoch_end(self, epoch: int, logs: Dict = None):
        """Called at the end of each epoch."""
        if logs is None:
            logs = {}

        # Add epoch number to logs
        epoch_log = {'epoch': epoch, **logs}
        self.training_log.append(epoch_log)

        # Check if this is the best model
        current_value = logs.get(self.monitor, 0)

        is_best = False
        if self.mode == 'max' and current_value > self.best_value:
            self.best_value = current_value
            is_best = True
        elif self.mode == 'min' and current_value < self.best_value:
            self.best_value = current_value
            is_best = True

        # Print progress
        print(f"Epoch {epoch + 1}: {self.monitor} = {current_value:.4f}" +
              (" (BEST)" if is_best else ""))

        # Save training log
        self._save_training_log()

    def _save_training_log(self):
        """Save training log to file."""
        log_file = self.log_dir / 'training_log.json'
        with open(log_file, 'w') as f:
            json.dump(self.training_log, f, indent=2)


class ModelTrainer:
    """
    Main training class following Template Method pattern.
    Handles the complete training pipeline.
    """

    def __init__(self,
                 model: BaseModel,
                 config: Config = None):
        """
        Initialize trainer.

        Args:
            model: Model to train
            config: Configuration object
        """
        self.model = model
        self.config = config or Config()
        self.callbacks = []
        self.training_history = None

        # Create necessary directories
        self.config.create_directories()

    def add_callback(self, callback: keras.callbacks.Callback):
        """
        Add a callback to the training process.

        Args:
            callback: Keras callback
        """
        self.callbacks.append(callback)

    def setup_default_callbacks(self,
                               model_name: str,
                               monitor_metric: str = 'val_accuracy') -> List[keras.callbacks.Callback]:
        """
        Setup default callbacks for training.

        Args:
            model_name: Name of the model for saving
            monitor_metric: Metric to monitor

        Returns:
            List of callbacks
        """
        callbacks = []

        # Model checkpoint
        checkpoint_path = self.config.MODELS_SAVE_PATH / f"{model_name}_best.h5"
        checkpoint = keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor=monitor_metric,
            mode='max' if 'accuracy' in monitor_metric else 'min',
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        )
        callbacks.append(checkpoint)

        # Early stopping
        early_stopping = keras.callbacks.EarlyStopping(
            monitor=monitor_metric,
            patience=self.config.EARLY_STOPPING_PATIENCE,
            mode='max' if 'accuracy' in monitor_metric else 'min',
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stopping)

        # Reduce learning rate on plateau
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor=monitor_metric,
            factor=0.2,
            patience=self.config.REDUCE_LR_PATIENCE,
            mode='max' if 'accuracy' in monitor_metric else 'min',
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(reduce_lr)

        # TensorBoard logging
        log_dir = self.config.LOGS_PATH / f"{model_name}_{int(time.time())}"
        tensorboard = keras.callbacks.TensorBoard(
            log_dir=str(log_dir),
            histogram_freq=1,
            write_graph=True,
            write_images=True,
            update_freq='epoch'
        )
        callbacks.append(tensorboard)

        # Custom training callback
        training_callback = TrainingCallback(
            log_dir=str(log_dir),
            monitor=monitor_metric
        )
        callbacks.append(training_callback)

        return callbacks

    def compile_model(self,
                     optimizer: str = 'adam',
                     learning_rate: float = None,
                     loss: str = 'categorical_crossentropy',
                     metrics: List[str] = None):
        """
        Compile the model with specified parameters.

        Args:
            optimizer: Optimizer name
            learning_rate: Learning rate
            loss: Loss function
            metrics: List of metrics
        """
        learning_rate = learning_rate or self.config.LEARNING_RATE
        metrics = metrics or ['accuracy', 'precision', 'recall']

        self.model.compile_model(
            optimizer=optimizer,
            learning_rate=learning_rate,
            loss=loss,
            metrics=metrics
        )

        print(f"Model compiled with {optimizer} optimizer (lr={learning_rate})")
        print(f"Loss: {loss}, Metrics: {metrics}")

    def train(self,
              train_dataset: tf.data.Dataset,
              validation_dataset: tf.data.Dataset,
              epochs: int = None,
              class_weights: Dict[int, float] = None,
              custom_callbacks: List[keras.callbacks.Callback] = None) -> keras.callbacks.History:
        """
        Train the model using Template Method pattern.

        Args:
            train_dataset: Training dataset
            validation_dataset: Validation dataset
            epochs: Number of epochs
            class_weights: Class weights for imbalanced data
            custom_callbacks: Additional custom callbacks

        Returns:
            Training history
        """
        epochs = epochs or self.config.EPOCHS

        # Setup callbacks
        model_name = f"{self.model.name}_{int(time.time())}"
        default_callbacks = self.setup_default_callbacks(model_name)

        all_callbacks = default_callbacks + self.callbacks
        if custom_callbacks:
            all_callbacks.extend(custom_callbacks)

        print(f"\nStarting training for {epochs} epochs...")
        print(f"Model: {self.model.name}")
        print(f"Callbacks: {len(all_callbacks)}")

        # Train the model
        self.training_history = self.model.train(
            train_data=train_dataset,
            validation_data=validation_dataset,
            epochs=epochs,
            callbacks=all_callbacks
        )

        # Save final model
        final_model_path = self.config.MODELS_SAVE_PATH / f"{model_name}_final.h5"
        self.model.save_model(str(final_model_path))

        print(f"\nTraining completed!")
        print(f"Final model saved to: {final_model_path}")

        return self.training_history

    def fine_tune(self,
                  train_dataset: tf.data.Dataset,
                  validation_dataset: tf.data.Dataset,
                  fine_tune_epochs: int = 10,
                  fine_tune_lr: float = 1e-5) -> keras.callbacks.History:
        """
        Fine-tune a pre-trained model.

        Args:
            train_dataset: Training dataset
            validation_dataset: Validation dataset
            fine_tune_epochs: Number of fine-tuning epochs
            fine_tune_lr: Fine-tuning learning rate

        Returns:
            Fine-tuning history
        """
        print(f"\nStarting fine-tuning for {fine_tune_epochs} epochs...")

        # Unfreeze some layers if it's a transfer learning model
        if hasattr(self.model, 'unfreeze_top_layers'):
            self.model.unfreeze_top_layers(20)  # Unfreeze top 20 layers

        # Recompile with lower learning rate
        self.compile_model(learning_rate=fine_tune_lr)

        # Setup callbacks for fine-tuning
        model_name = f"{self.model.name}_finetuned_{int(time.time())}"
        callbacks = self.setup_default_callbacks(model_name, monitor_metric='val_accuracy')

        # Fine-tune
        fine_tune_history = self.model.train(
            train_data=train_dataset,
            validation_data=validation_dataset,
            epochs=fine_tune_epochs,
            callbacks=callbacks
        )

        # Save fine-tuned model
        fine_tuned_path = self.config.MODELS_SAVE_PATH / f"{model_name}.h5"
        self.model.save_model(str(fine_tuned_path))

        print(f"Fine-tuning completed!")
        print(f"Fine-tuned model saved to: {fine_tuned_path}")

        return fine_tune_history

    def get_training_summary(self) -> Dict[str, Any]:
        """
        Get summary of training results.

        Returns:
            Training summary dictionary
        """
        if self.training_history is None:
            return {"error": "No training history available"}

        history = self.training_history.history

        # Get best values
        best_train_acc = max(history.get('accuracy', [0]))
        best_val_acc = max(history.get('val_accuracy', [0]))
        best_train_loss = min(history.get('loss', [float('inf')]))
        best_val_loss = min(history.get('val_loss', [float('inf')]))

        # Get final values
        final_train_acc = history.get('accuracy', [0])[-1]
        final_val_acc = history.get('val_accuracy', [0])[-1]
        final_train_loss = history.get('loss', [0])[-1]
        final_val_loss = history.get('val_loss', [0])[-1]

        summary = {
            'model_name': self.model.name,
            'total_epochs': len(history.get('loss', [])),
            'best_metrics': {
                'train_accuracy': best_train_acc,
                'validation_accuracy': best_val_acc,
                'train_loss': best_train_loss,
                'validation_loss': best_val_loss
            },
            'final_metrics': {
                'train_accuracy': final_train_acc,
                'validation_accuracy': final_val_acc,
                'train_loss': final_train_loss,
                'validation_loss': final_val_loss
            },
            'trainable_parameters': self.model.get_trainable_parameters()
        }

        return summary


class MultiModelTrainer:
    """
    Trainer for training multiple models and comparing them.
    Demonstrates Strategy pattern usage.
    """

    def __init__(self,
                 models: List[BaseModel],
                 config: Config = None):
        """
        Initialize multi-model trainer.

        Args:
            models: List of models to train
            config: Configuration object
        """
        self.models = models
        self.config = config or Config()
        self.trainers = [ModelTrainer(model, config) for model in models]
        self.results = {}

    def train_all_models(self,
                        train_dataset: tf.data.Dataset,
                        validation_dataset: tf.data.Dataset,
                        epochs: int = None) -> Dict[str, Any]:
        """
        Train all models and collect results.

        Args:
            train_dataset: Training dataset
            validation_dataset: Validation dataset
            epochs: Number of epochs

        Returns:
            Dictionary of training results for all models
        """
        epochs = epochs or self.config.EPOCHS

        print(f"Training {len(self.models)} models...")

        for i, (model, trainer) in enumerate(zip(self.models, self.trainers)):
            print(f"\n{'='*50}")
            print(f"Training Model {i+1}/{len(self.models)}: {model.name}")
            print(f"{'='*50}")

            try:
                # Compile model
                trainer.compile_model()

                # Train model
                history = trainer.train(
                    train_dataset=train_dataset,
                    validation_dataset=validation_dataset,
                    epochs=epochs
                )

                # Get summary
                summary = trainer.get_training_summary()
                self.results[model.name] = {
                    'summary': summary,
                    'history': history.history,
                    'status': 'success'
                }

            except Exception as e:
                print(f"Error training {model.name}: {str(e)}")
                self.results[model.name] = {
                    'error': str(e),
                    'status': 'failed'
                }

        return self.results

    def get_best_model(self, metric: str = 'validation_accuracy') -> str:
        """
        Get the name of the best performing model.

        Args:
            metric: Metric to compare models on

        Returns:
            Name of best model
        """
        best_model = None
        best_score = -1

        for model_name, result in self.results.items():
            if result['status'] == 'success':
                score = result['summary']['best_metrics'].get(metric, 0)
                if score > best_score:
                    best_score = score
                    best_model = model_name

        return best_model

    def compare_models(self) -> Dict[str, Any]:
        """
        Compare all trained models.

        Returns:
            Comparison results
        """
        comparison = {
            'models_trained': len([r for r in self.results.values() if r['status'] == 'success']),
            'models_failed': len([r for r in self.results.values() if r['status'] == 'failed']),
            'best_model': self.get_best_model(),
            'model_rankings': []
        }

        # Rank models by validation accuracy
        successful_models = [
            (name, result) for name, result in self.results.items()
            if result['status'] == 'success'
        ]

        successful_models.sort(
            key=lambda x: x[1]['summary']['best_metrics'].get('validation_accuracy', 0),
            reverse=True
        )

        for rank, (model_name, result) in enumerate(successful_models, 1):
            metrics = result['summary']['best_metrics']
            comparison['model_rankings'].append({
                'rank': rank,
                'model': model_name,
                'validation_accuracy': metrics.get('validation_accuracy', 0),
                'train_accuracy': metrics.get('train_accuracy', 0),
                'validation_loss': metrics.get('validation_loss', float('inf')),
                'parameters': result['summary']['trainable_parameters']
            })

        return comparison

