"""
Tests for training components.
"""

import pytest
import numpy as np
import tensorflow as tf
from pathlib import Path
import tempfile
import json

# Add src to path
import sys
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from training.trainer import TrainingCallback, ModelTrainer, MultiModelTrainer
from models.base_model import BaseModel
from config.config import DevelopmentConfig


class MockModel(BaseModel):
    """Mock model for testing training functionality."""

    def build_model(self):
        """Build a simple mock model."""
        inputs = tf.keras.Input(shape=self.input_shape)
        x = tf.keras.layers.Flatten()(inputs)
        x = tf.keras.layers.Dense(32, activation='relu')(x)
        outputs = tf.keras.layers.Dense(self.num_classes, activation='softmax')(x)
        return tf.keras.Model(inputs=inputs, outputs=outputs, name=self.name)

    def get_preprocessing_function(self):
        """Get mock preprocessing function."""
        def preprocess(image):
            return tf.cast(image, tf.float32) / 255.0
        return preprocess


class TestTrainingCallback:
    """Test cases for TrainingCallback class."""

    def test_callback_initialization(self, tmp_path):
        """Test callback initialization."""
        callback = TrainingCallback(
            log_dir=str(tmp_path),
            save_best_only=True,
            monitor='val_accuracy',
            mode='max'
        )

        assert callback.log_dir == tmp_path
        assert callback.save_best_only is True
        assert callback.monitor == 'val_accuracy'
        assert callback.mode == 'max'
        assert callback.best_value == float('-inf')
        assert callback.training_log == []

    def test_callback_on_epoch_end(self, tmp_path):
        """Test callback epoch end functionality."""
        callback = TrainingCallback(log_dir=str(tmp_path))

        # Simulate epoch end
        logs = {'val_accuracy': 0.85, 'loss': 0.3, 'val_loss': 0.4}
        callback.on_epoch_end(0, logs)

        assert len(callback.training_log) == 1
        assert callback.training_log[0]['epoch'] == 0
        assert callback.training_log[0]['val_accuracy'] == 0.85
        assert callback.best_value == 0.85

        # Test improvement detection
        logs2 = {'val_accuracy': 0.90, 'loss': 0.25, 'val_loss': 0.35}
        callback.on_epoch_end(1, logs2)

        assert callback.best_value == 0.90
        assert len(callback.training_log) == 2

    def test_callback_saves_log(self, tmp_path):
        """Test that callback saves training log."""
        callback = TrainingCallback(log_dir=str(tmp_path))

        logs = {'val_accuracy': 0.85, 'loss': 0.3}
        callback.on_epoch_end(0, logs)

        log_file = tmp_path / 'training_log.json'
        assert log_file.exists()

        with open(log_file, 'r') as f:
            saved_log = json.load(f)

        assert len(saved_log) == 1
        assert saved_log[0]['epoch'] == 0


class TestModelTrainer:
    """Test cases for ModelTrainer class."""

    @pytest.fixture
    def mock_datasets(self):
        """Create mock datasets for testing."""
        # Create simple datasets
        x_train = tf.random.uniform((20, 16, 16, 3))
        y_train = tf.one_hot(tf.random.uniform((20,), 0, 2, dtype=tf.int32), 2)
        train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(4)

        x_val = tf.random.uniform((8, 16, 16, 3))
        y_val = tf.one_hot(tf.random.uniform((8,), 0, 2, dtype=tf.int32), 2)
        val_dataset = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(4)

        return train_dataset, val_dataset

    def test_trainer_initialization(self):
        """Test trainer initialization."""
        model = MockModel("test", (16, 16, 3), 2)
        config = DevelopmentConfig()

        trainer = ModelTrainer(model, config)

        assert trainer.model == model
        assert trainer.config == config
        assert trainer.callbacks == []
        assert trainer.training_history is None

    def test_add_callback(self):
        """Test adding callbacks."""
        model = MockModel("test", (16, 16, 3), 2)
        trainer = ModelTrainer(model)

        callback = tf.keras.callbacks.EarlyStopping(patience=3)
        trainer.add_callback(callback)

        assert len(trainer.callbacks) == 1
        assert trainer.callbacks[0] == callback

    def test_compile_model(self):
        """Test model compilation."""
        model = MockModel("test", (16, 16, 3), 2)
        trainer = ModelTrainer(model)

        trainer.compile_model(
            optimizer='adam',
            learning_rate=0.001,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        assert model.model is not None
        assert model.model.optimizer is not None

    def test_setup_default_callbacks(self, tmp_path):
        """Test setting up default callbacks."""
        model = MockModel("test", (16, 16, 3), 2)
        config = DevelopmentConfig()
        config.MODELS_SAVE_PATH = tmp_path / "models"
        config.LOGS_PATH = tmp_path / "logs"

        trainer = ModelTrainer(model, config)

        callbacks = trainer.setup_default_callbacks("test_model")

        assert len(callbacks) >= 4  # Should have multiple default callbacks

        # Check types of callbacks
        callback_types = [type(cb).__name__ for cb in callbacks]
        assert 'ModelCheckpoint' in callback_types
        assert 'EarlyStopping' in callback_types
        assert 'ReduceLROnPlateau' in callback_types

    def test_train_simple_model(self, mock_datasets, tmp_path):
        """Test training a simple model."""
        train_dataset, val_dataset = mock_datasets

        model = MockModel("test", (16, 16, 3), 2)
        config = DevelopmentConfig()
        config.EPOCHS = 2  # Short training for testing
        config.MODELS_SAVE_PATH = tmp_path / "models"
        config.LOGS_PATH = tmp_path / "logs"

        trainer = ModelTrainer(model, config)
        trainer.compile_model()

        history = trainer.train(
            train_dataset=train_dataset,
            validation_dataset=val_dataset,
            epochs=2
        )

        assert history is not None
        assert 'loss' in history.history
        assert 'val_loss' in history.history
        assert len(history.history['loss']) == 2

    def test_get_training_summary(self, mock_datasets, tmp_path):
        """Test getting training summary."""
        train_dataset, val_dataset = mock_datasets

        model = MockModel("test", (16, 16, 3), 2)
        config = DevelopmentConfig()
        config.EPOCHS = 2
        config.MODELS_SAVE_PATH = tmp_path / "models"
        config.LOGS_PATH = tmp_path / "logs"

        trainer = ModelTrainer(model, config)
        trainer.compile_model()

        # Train model
        trainer.train(
            train_dataset=train_dataset,
            validation_dataset=val_dataset,
            epochs=2
        )

        # Get summary
        summary = trainer.get_training_summary()

        assert 'model_name' in summary
        assert 'total_epochs' in summary
        assert 'best_metrics' in summary
        assert 'final_metrics' in summary
        assert summary['total_epochs'] == 2

    def test_training_summary_without_history(self):
        """Test training summary when no training has occurred."""
        model = MockModel("test", (16, 16, 3), 2)
        trainer = ModelTrainer(model)

        summary = trainer.get_training_summary()

        assert 'error' in summary
        assert summary['error'] == "No training history available"


class TestMultiModelTrainer:
    """Test cases for MultiModelTrainer class."""

    @pytest.fixture
    def mock_models(self):
        """Create mock models for testing."""
        models = [
            MockModel("model1", (16, 16, 3), 2),
            MockModel("model2", (16, 16, 3), 2),
        ]
        return models

    @pytest.fixture
    def mock_datasets(self):
        """Create mock datasets for testing."""
        x_train = tf.random.uniform((12, 16, 16, 3))
        y_train = tf.one_hot(tf.random.uniform((12,), 0, 2, dtype=tf.int32), 2)
        train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(4)

        x_val = tf.random.uniform((8, 16, 16, 3))
        y_val = tf.one_hot(tf.random.uniform((8,), 0, 2, dtype=tf.int32), 2)
        val_dataset = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(4)

        return train_dataset, val_dataset

    def test_multi_trainer_initialization(self, mock_models):
        """Test multi-model trainer initialization."""
        config = DevelopmentConfig()
        trainer = MultiModelTrainer(mock_models, config)

        assert trainer.models == mock_models
        assert trainer.config == config
        assert len(trainer.trainers) == len(mock_models)
        assert trainer.results == {}

    def test_train_all_models(self, mock_models, mock_datasets, tmp_path):
        """Test training all models."""
        train_dataset, val_dataset = mock_datasets

        config = DevelopmentConfig()
        config.EPOCHS = 1  # Very short training
        config.MODELS_SAVE_PATH = tmp_path / "models"
        config.LOGS_PATH = tmp_path / "logs"

        trainer = MultiModelTrainer(mock_models, config)

        results = trainer.train_all_models(
            train_dataset=train_dataset,
            validation_dataset=val_dataset,
            epochs=1
        )

        assert len(results) == len(mock_models)
        assert all('status' in result for result in results.values())

    def test_get_best_model(self, mock_models):
        """Test getting best model."""
        trainer = MultiModelTrainer(mock_models)

        # Mock some results
        trainer.results = {
            'model1': {
                'status': 'success',
                'summary': {
                    'best_metrics': {'validation_accuracy': 0.8}
                }
            },
            'model2': {
                'status': 'success',
                'summary': {
                    'best_metrics': {'validation_accuracy': 0.9}
                }
            }
        }

        best_model = trainer.get_best_model()
        assert best_model == 'model2'

    def test_compare_models(self, mock_models):
        """Test model comparison."""
        trainer = MultiModelTrainer(mock_models)

        # Mock results
        trainer.results = {
            'model1': {
                'status': 'success',
                'summary': {
                    'best_metrics': {
                        'validation_accuracy': 0.8,
                        'train_accuracy': 0.85,
                        'validation_loss': 0.5
                    },
                    'trainable_parameters': 1000
                }
            },
            'model2': {
                'status': 'failed',
                'error': 'Test error'
            }
        }

        comparison = trainer.compare_models()

        assert comparison['models_trained'] == 1
        assert comparison['models_failed'] == 1
        assert comparison['best_model'] == 'model1'
        assert len(comparison['model_rankings']) == 1
        assert comparison['model_rankings'][0]['model'] == 'model1'
        assert comparison['model_rankings'][0]['rank'] == 1

    def test_compare_models_no_successful_models(self, mock_models):
        """Test comparison when no models succeed."""
        trainer = MultiModelTrainer(mock_models)

        # Mock all failed results
        trainer.results = {
            'model1': {'status': 'failed', 'error': 'Error 1'},
            'model2': {'status': 'failed', 'error': 'Error 2'}
        }

        comparison = trainer.compare_models()

        assert comparison['models_trained'] == 0
        assert comparison['models_failed'] == 2
        assert comparison['best_model'] is None
        assert len(comparison['model_rankings']) == 0


# Integration tests
class TestTrainingIntegration:
    """Integration tests for training components."""

    def test_full_training_pipeline(self, tmp_path):
        """Test complete training pipeline with real model."""
        # Create simple dataset
        x_train = tf.random.uniform((16, 32, 32, 3))
        y_train = tf.one_hot(tf.random.uniform((16,), 0, 2, dtype=tf.int32), 2)
        train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(4)

        x_val = tf.random.uniform((8, 32, 32, 3))
        y_val = tf.one_hot(tf.random.uniform((8,), 0, 2, dtype=tf.int32), 2)
        val_dataset = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(4)

        # Create model
        model = MockModel("integration_test", (32, 32, 3), 2)

        # Setup config
        config = DevelopmentConfig()
        config.EPOCHS = 2
        config.MODELS_SAVE_PATH = tmp_path / "models"
        config.LOGS_PATH = tmp_path / "logs"

        # Train model
        trainer = ModelTrainer(model, config)
        trainer.compile_model()

        history = trainer.train(
            train_dataset=train_dataset,
            validation_dataset=val_dataset,
            epochs=2
        )

        # Verify training completed
        assert history is not None
        assert len(history.history['loss']) == 2

        # Verify model was saved
        model_files = list((tmp_path / "models").glob("*.h5"))
        assert len(model_files) > 0

        # Verify logs were created
        log_dirs = list((tmp_path / "logs").glob("*"))
        assert len(log_dirs) > 0


if __name__ == "__main__":
    pytest.main([__file__])

