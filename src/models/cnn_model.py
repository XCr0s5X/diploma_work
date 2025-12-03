"""
Convolutional Neural Network model implementation.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Tuple

from .base_model import BaseModel, ModelFactory


class CNNModel(BaseModel):
    """
    Custom CNN model for fruit disease detection.
    Implements the Strategy pattern.
    """

    def __init__(self,
                 input_shape: Tuple[int, int, int] = (224, 224, 3),
                 num_classes: int = 2,
                 dropout_rate: float = 0.5):
        """
        Initialize CNN model.

        Args:
            input_shape: Input image shape
            num_classes: Number of output classes
            dropout_rate: Dropout rate for regularization
        """
        super().__init__(name="CNN", input_shape=input_shape, num_classes=num_classes)
        self.dropout_rate = dropout_rate

    def build_model(self) -> keras.Model:
        """
        Build CNN architecture.

        Returns:
            Keras model
        """
        inputs = keras.Input(shape=self.input_shape)

        # First convolutional block
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)

        # Second convolutional block
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)

        # Third convolutional block
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)

        # Fourth convolutional block
        x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)

        # Global average pooling and classification head
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout_rate)(x)

        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout_rate)(x)

        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)

        model = keras.Model(inputs=inputs, outputs=outputs, name=self.name)

        return model

    def get_preprocessing_function(self):
        """
        Get preprocessing function for CNN model.

        Returns:
            Preprocessing function
        """
        def preprocess(image):
            """Normalize pixel values to [0, 1] range."""
            return tf.cast(image, tf.float32) / 255.0

        return preprocess


class ImprovedCNNModel(BaseModel):
    """
    Improved CNN model with residual connections and attention.
    """

    def __init__(self,
                 input_shape: Tuple[int, int, int] = (224, 224, 3),
                 num_classes: int = 2,
                 dropout_rate: float = 0.3):
        """
        Initialize improved CNN model.

        Args:
            input_shape: Input image shape
            num_classes: Number of output classes
            dropout_rate: Dropout rate for regularization
        """
        super().__init__(name="ImprovedCNN", input_shape=input_shape, num_classes=num_classes)
        self.dropout_rate = dropout_rate

    def _residual_block(self, x, filters: int, kernel_size: int = 3, stride: int = 1):
        """
        Create a residual block.

        Args:
            x: Input tensor
            filters: Number of filters
            kernel_size: Kernel size
            stride: Stride

        Returns:
            Output tensor
        """
        shortcut = x

        # First conv layer
        x = layers.Conv2D(filters, kernel_size, strides=stride, padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)

        # Second conv layer
        x = layers.Conv2D(filters, kernel_size, padding='same')(x)
        x = layers.BatchNormalization()(x)

        # Shortcut connection
        if stride != 1 or shortcut.shape[-1] != filters:
            shortcut = layers.Conv2D(filters, 1, strides=stride, padding='same')(shortcut)
            shortcut = layers.BatchNormalization()(shortcut)

        x = layers.Add()([x, shortcut])
        x = layers.ReLU()(x)

        return x

    def _attention_block(self, x):
        """
        Create a channel attention block.

        Args:
            x: Input tensor

        Returns:
            Output tensor with attention applied
        """
        # Global average pooling
        gap = layers.GlobalAveragePooling2D()(x)

        # Fully connected layers
        attention = layers.Dense(x.shape[-1] // 8, activation='relu')(gap)
        attention = layers.Dense(x.shape[-1], activation='sigmoid')(attention)

        # Reshape and apply attention
        attention = layers.Reshape((1, 1, x.shape[-1]))(attention)
        x = layers.Multiply()([x, attention])

        return x

    def build_model(self) -> keras.Model:
        """
        Build improved CNN architecture with residual connections and attention.

        Returns:
            Keras model
        """
        inputs = keras.Input(shape=self.input_shape)

        # Initial convolution
        x = layers.Conv2D(64, (7, 7), strides=2, padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D((3, 3), strides=2, padding='same')(x)

        # Residual blocks
        x = self._residual_block(x, 64)
        x = self._residual_block(x, 64)
        x = layers.Dropout(0.1)(x)

        x = self._residual_block(x, 128, stride=2)
        x = self._residual_block(x, 128)
        x = self._attention_block(x)
        x = layers.Dropout(0.2)(x)

        x = self._residual_block(x, 256, stride=2)
        x = self._residual_block(x, 256)
        x = self._attention_block(x)
        x = layers.Dropout(0.3)(x)

        x = self._residual_block(x, 512, stride=2)
        x = self._residual_block(x, 512)
        x = self._attention_block(x)

        # Global average pooling and classification
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout_rate)(x)

        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)

        model = keras.Model(inputs=inputs, outputs=outputs, name=self.name)

        return model

    def get_preprocessing_function(self):
        """
        Get preprocessing function for improved CNN model.

        Returns:
            Preprocessing function
        """
        def preprocess(image):
            """Normalize pixel values to [0, 1] range."""
            return tf.cast(image, tf.float32) / 255.0

        return preprocess


# Register models with factory
ModelFactory.register_model("cnn", CNNModel)
ModelFactory.register_model("improved_cnn", ImprovedCNNModel)

