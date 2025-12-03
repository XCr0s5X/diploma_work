"""
Base model interface following Strategy pattern and SOLID principles.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple
import tensorflow as tf
from tensorflow import keras


class BaseModel(ABC):
    """
    Abstract base class for all disease detection models.
    Follows Strategy pattern and Interface Segregation Principle.
    """

    def __init__(self, name: str, input_shape: Tuple[int, int, int], num_classes: int):
        """
        Initialize base model.

        Args:
            name: Model name
            input_shape: Input image shape (height, width, channels)
            num_classes: Number of output classes
        """
        self.name = name
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None

    @abstractmethod
    def build_model(self) -> keras.Model:
        """
        Build and return the model architecture.

        Returns:
            Compiled Keras model
        """
        pass

    @abstractmethod
    def get_preprocessing_function(self):
        """
        Get the preprocessing function for this model.

        Returns:
            Preprocessing function
        """
        pass

    def compile_model(self,
                     optimizer: str = 'adam',
                     learning_rate: float = 0.001,
                     loss: str = 'categorical_crossentropy',
                     metrics: list = None) -> None:
        """
        Compile the model with specified parameters.

        Args:
            optimizer: Optimizer name
            learning_rate: Learning rate
            loss: Loss function
            metrics: List of metrics to track
        """
        if metrics is None:
            metrics = ['accuracy', 'precision', 'recall']

        if self.model is None:
            self.model = self.build_model()

        # Configure optimizer
        if optimizer == 'adam':
            opt = keras.optimizers.Adam(learning_rate=learning_rate)
        elif optimizer == 'sgd':
            opt = keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
        else:
            opt = optimizer

        self.model.compile(
            optimizer=opt,
            loss=loss,
            metrics=metrics
        )

    def train(self,
              train_data: tf.data.Dataset,
              validation_data: tf.data.Dataset,
              epochs: int,
              callbacks: list = None) -> keras.callbacks.History:
        """
        Train the model.

        Args:
            train_data: Training dataset
            validation_data: Validation dataset
            epochs: Number of epochs
            callbacks: List of callbacks

        Returns:
            Training history
        """
        if self.model is None:
            raise ValueError("Model must be compiled before training")

        self.history = self.model.fit(
            train_data,
            validation_data=validation_data,
            epochs=epochs,
            callbacks=callbacks or []
        )

        return self.history

    def predict(self, data: tf.data.Dataset) -> tf.Tensor:
        """
        Make predictions on data.

        Args:
            data: Input data

        Returns:
            Predictions
        """
        if self.model is None:
            raise ValueError("Model must be compiled before prediction")

        return self.model.predict(data)

    def evaluate(self, data: tf.data.Dataset) -> Dict[str, float]:
        """
        Evaluate model performance.

        Args:
            data: Test data

        Returns:
            Dictionary of metrics
        """
        if self.model is None:
            raise ValueError("Model must be compiled before evaluation")

        results = self.model.evaluate(data, return_dict=True)
        return results

    def save_model(self, filepath: str) -> None:
        """
        Save the model to disk.

        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("Model must be compiled before saving")

        self.model.save(filepath)

    def load_model(self, filepath: str) -> None:
        """
        Load a model from disk.

        Args:
            filepath: Path to the saved model
        """
        self.model = keras.models.load_model(filepath)

    def get_model_summary(self) -> str:
        """
        Get model architecture summary.

        Returns:
            Model summary string
        """
        if self.model is None:
            self.model = self.build_model()

        return self.model.summary()

    def get_trainable_parameters(self) -> int:
        """
        Get number of trainable parameters.

        Returns:
            Number of trainable parameters
        """
        if self.model is None:
            self.model = self.build_model()

        return self.model.count_params()


class ModelFactory:
    """Factory pattern for creating models."""

    _models = {}

    @classmethod
    def register_model(cls, model_type: str, model_class):
        """Register a new model type."""
        cls._models[model_type] = model_class

    @classmethod
    def create_model(cls, model_type: str, **kwargs) -> BaseModel:
        """
        Create a model instance.

        Args:
            model_type: Type of model to create
            **kwargs: Model parameters

        Returns:
            Model instance
        """
        if model_type not in cls._models:
            raise ValueError(f"Unknown model type: {model_type}")

        return cls._models[model_type](**kwargs)

    @classmethod
    def list_available_models(cls) -> list:
        """Get list of available model types."""
        return list(cls._models.keys())

