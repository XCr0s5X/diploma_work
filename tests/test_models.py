"""
Tests for model implementations.
"""

import pytest
import numpy as np
import tensorflow as tf
from pathlib import Path

# Add src to path
import sys
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from models.base_model import BaseModel, ModelFactory
from models.cnn_model import CNNModel, ImprovedCNNModel
from models.transfer_learning_model import TransferLearningModel, EnsembleTransferModel


class MockModel(BaseModel):
    """Mock model for testing base functionality."""

    def build_model(self):
        """Build a simple mock model."""
        inputs = tf.keras.Input(shape=self.input_shape)
        x = tf.keras.layers.Flatten()(inputs)
        x = tf.keras.layers.Dense(64, activation='relu')(x)
        outputs = tf.keras.layers.Dense(self.num_classes, activation='softmax')(x)
        return tf.keras.Model(inputs=inputs, outputs=outputs, name=self.name)

    def get_preprocessing_function(self):
        """Get mock preprocessing function."""
        def preprocess(image):
            return tf.cast(image, tf.float32) / 255.0
        return preprocess


class TestBaseModel:
    """Test cases for BaseModel abstract class."""

    def test_base_model_initialization(self):
        """Test base model initialization."""
        model = MockModel(
            name="test_model",
            input_shape=(32, 32, 3),
            num_classes=2
        )

        assert model.name == "test_model"
        assert model.input_shape == (32, 32, 3)
        assert model.num_classes == 2
        assert model.model is None
        assert model.history is None

    def test_compile_model(self):
        """Test model compilation."""
        model = MockModel("test", (32, 32, 3), 2)

        model.compile_model(
            optimizer='adam',
            learning_rate=0.001,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        assert model.model is not None
        assert model.model.optimizer is not None

    def test_get_model_summary(self):
        """Test getting model summary."""
        model = MockModel("test", (32, 32, 3), 2)

        summary = model.get_model_summary()
        assert summary is None  # Summary prints to console, returns None

    def test_get_trainable_parameters(self):
        """Test getting trainable parameters count."""
        model = MockModel("test", (32, 32, 3), 2)

        param_count = model.get_trainable_parameters()
        assert isinstance(param_count, int)
        assert param_count > 0

    def test_predict_without_compilation_raises_error(self):
        """Test that prediction without compilation raises error."""
        model = MockModel("test", (32, 32, 3), 2)

        # Create dummy data
        data = tf.random.uniform((4, 32, 32, 3))
        dataset = tf.data.Dataset.from_tensor_slices(data).batch(2)

        with pytest.raises(ValueError, match="Model must be compiled"):
            model.predict(dataset)

    def test_save_and_load_model(self, tmp_path):
        """Test model saving and loading."""
        model = MockModel("test", (32, 32, 3), 2)
        model.compile_model()

        # Save model
        save_path = tmp_path / "test_model.h5"
        model.save_model(str(save_path))

        assert save_path.exists()

        # Load model
        new_model = MockModel("test", (32, 32, 3), 2)
        new_model.load_model(str(save_path))

        assert new_model.model is not None


class TestModelFactory:
    """Test cases for ModelFactory class."""

    def test_register_model(self):
        """Test model registration."""
        # Register mock model
        ModelFactory.register_model("mock", MockModel)

        assert "mock" in ModelFactory.list_available_models()

    def test_create_model(self):
        """Test model creation through factory."""
        # Register and create mock model
        ModelFactory.register_model("mock", MockModel)

        model = ModelFactory.create_model(
            "mock",
            name="factory_test",
            input_shape=(32, 32, 3),
            num_classes=2
        )

        assert isinstance(model, MockModel)
        assert model.name == "factory_test"

    def test_create_unknown_model_raises_error(self):
        """Test that creating unknown model raises error."""
        with pytest.raises(ValueError, match="Unknown model type"):
            ModelFactory.create_model("unknown_model")

    def test_list_available_models(self):
        """Test listing available models."""
        available_models = ModelFactory.list_available_models()
        assert isinstance(available_models, list)


class TestCNNModel:
    """Test cases for CNNModel class."""

    def test_cnn_model_initialization(self):
        """Test CNN model initialization."""
        model = CNNModel(
            input_shape=(64, 64, 3),
            num_classes=2,
            dropout_rate=0.5
        )

        assert model.name == "CNN"
        assert model.input_shape == (64, 64, 3)
        assert model.num_classes == 2
        assert model.dropout_rate == 0.5

    def test_build_model(self):
        """Test CNN model building."""
        model = CNNModel(input_shape=(64, 64, 3), num_classes=2)

        keras_model = model.build_model()

        assert isinstance(keras_model, tf.keras.Model)
        assert keras_model.input_shape == (None, 64, 64, 3)
        assert keras_model.output_shape == (None, 2)

    def test_get_preprocessing_function(self):
        """Test CNN preprocessing function."""
        model = CNNModel()
        preprocess_fn = model.get_preprocessing_function()

        # Test preprocessing
        image = tf.constant([[[[255.0, 128.0, 0.0]]]], dtype=tf.float32)
        processed = preprocess_fn(image)

        expected = tf.constant([[[[1.0, 0.5, 0.0]]]], dtype=tf.float32)
        tf.debugging.assert_near(processed, expected)

    def test_model_compilation_and_prediction(self):
        """Test model compilation and prediction."""
        model = CNNModel(input_shape=(32, 32, 3), num_classes=2)
        model.compile_model()

        # Create dummy data
        data = tf.random.uniform((4, 32, 32, 3))
        dataset = tf.data.Dataset.from_tensor_slices(data).batch(2)

        predictions = model.predict(dataset)

        assert predictions.shape == (4, 2)
        assert np.all(predictions >= 0) and np.all(predictions <= 1)


class TestImprovedCNNModel:
    """Test cases for ImprovedCNNModel class."""

    def test_improved_cnn_initialization(self):
        """Test improved CNN initialization."""
        model = ImprovedCNNModel(
            input_shape=(64, 64, 3),
            num_classes=2,
            dropout_rate=0.3
        )

        assert model.name == "ImprovedCNN"
        assert model.dropout_rate == 0.3

    def test_build_model_with_residual_blocks(self):
        """Test model building with residual blocks."""
        model = ImprovedCNNModel(input_shape=(64, 64, 3), num_classes=2)

        keras_model = model.build_model()

        assert isinstance(keras_model, tf.keras.Model)
        assert keras_model.input_shape == (None, 64, 64, 3)
        assert keras_model.output_shape == (None, 2)

        # Check that model has sufficient depth
        assert len(keras_model.layers) > 10  # Should have many layers due to residual blocks


class TestTransferLearningModel:
    """Test cases for TransferLearningModel class."""

    def test_transfer_learning_initialization(self):
        """Test transfer learning model initialization."""
        model = TransferLearningModel(
            backbone='resnet50',
            input_shape=(224, 224, 3),
            num_classes=2,
            trainable_layers=None
        )

        assert model.name == "TransferLearning_resnet50"
        assert model.backbone == 'resnet50'
        assert model.trainable_layers is None

    def test_invalid_backbone_raises_error(self):
        """Test that invalid backbone raises error."""
        with pytest.raises(ValueError, match="Unsupported backbone"):
            TransferLearningModel(backbone='invalid_backbone')

    def test_build_model_resnet50(self):
        """Test building model with ResNet50 backbone."""
        model = TransferLearningModel(
            backbone='resnet50',
            input_shape=(224, 224, 3),
            num_classes=2
        )

        keras_model = model.build_model()

        assert isinstance(keras_model, tf.keras.Model)
        assert keras_model.input_shape == (None, 224, 224, 3)
        assert keras_model.output_shape == (None, 2)

        # Check that base model is frozen
        assert not model.base_model.trainable

    def test_unfreeze_top_layers(self):
        """Test unfreezing top layers."""
        model = TransferLearningModel(backbone='resnet50')
        keras_model = model.build_model()

        # Initially frozen
        assert not model.base_model.trainable

        # Unfreeze top layers
        model.unfreeze_top_layers(10)

        # Should now be trainable
        assert model.base_model.trainable

    def test_freeze_all_layers(self):
        """Test freezing all layers."""
        model = TransferLearningModel(backbone='resnet50')
        keras_model = model.build_model()

        # Unfreeze first
        model.unfreeze_top_layers(10)
        assert model.base_model.trainable

        # Then freeze
        model.freeze_all_layers()
        assert not model.base_model.trainable

    def test_get_preprocessing_function(self):
        """Test preprocessing function for different backbones."""
        # Test ResNet50
        model_resnet = TransferLearningModel(backbone='resnet50')
        preprocess_fn = model_resnet.get_preprocessing_function()

        image = tf.constant([[[1.0, 1.0, 1.0]]], dtype=tf.float32)
        processed = preprocess_fn(image)

        # Should handle normalization
        assert processed.dtype == tf.float32

    def test_model_with_trainable_layers(self):
        """Test model with specified trainable layers."""
        model = TransferLearningModel(
            backbone='resnet50',
            trainable_layers=5
        )

        keras_model = model.build_model()

        # Base model should be trainable but with limited layers
        assert model.base_model.trainable


class TestEnsembleTransferModel:
    """Test cases for EnsembleTransferModel class."""

    def test_ensemble_initialization(self):
        """Test ensemble model initialization."""
        model = EnsembleTransferModel(
            backbones=['resnet50', 'efficientnetb0'],
            input_shape=(224, 224, 3),
            num_classes=2
        )

        assert model.name == "EnsembleTransfer"
        assert model.backbones == ['resnet50', 'efficientnetb0']
        assert len(model.weights) == 2
        assert sum(model.weights) == pytest.approx(1.0, rel=1e-3)

    def test_build_ensemble_model(self):
        """Test building ensemble model."""
        model = EnsembleTransferModel(
            backbones=['resnet50'],  # Single backbone for faster testing
            input_shape=(224, 224, 3),
            num_classes=2
        )

        keras_model = model.build_model()

        assert isinstance(keras_model, tf.keras.Model)
        assert keras_model.input_shape == (None, 224, 224, 3)
        assert keras_model.output_shape == (None, 2)
        assert len(model.base_models) == 1

    def test_ensemble_with_custom_weights(self):
        """Test ensemble with custom weights."""
        model = EnsembleTransferModel(
            backbones=['resnet50', 'efficientnetb0'],
            weights=[0.7, 0.3]
        )

        assert model.weights == [0.7, 0.3]

    def test_get_preprocessing_function(self):
        """Test ensemble preprocessing function."""
        model = EnsembleTransferModel(backbones=['resnet50'])
        preprocess_fn = model.get_preprocessing_function()

        # Should use first backbone's preprocessing
        image = tf.constant([[[1.0, 1.0, 1.0]]], dtype=tf.float32)
        processed = preprocess_fn(image)

        assert processed.dtype == tf.float32


# Integration tests for model factory with actual models
class TestModelFactoryIntegration:
    """Integration tests for ModelFactory with actual model implementations."""

    def test_create_all_registered_models(self):
        """Test creating all models registered in factory."""
        # These models should be registered by importing the modules
        expected_models = ['cnn', 'improved_cnn', 'resnet50', 'efficientnetb0']

        available_models = ModelFactory.list_available_models()

        for model_type in expected_models:
            if model_type in available_models:
                model = ModelFactory.create_model(
                    model_type,
                    input_shape=(64, 64, 3),
                    num_classes=2
                )
                assert isinstance(model, BaseModel)
                assert model.input_shape == (64, 64, 3)
                assert model.num_classes == 2


if __name__ == "__main__":
    pytest.main([__file__])

