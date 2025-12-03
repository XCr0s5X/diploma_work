"""
Transfer learning models using pre-trained networks.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import (
    ResNet50, VGG16, InceptionV3, EfficientNetB0, MobileNetV2
)
from typing import Tuple, Optional

from .base_model import BaseModel, ModelFactory


class TransferLearningModel(BaseModel):
    """
    Transfer learning model using pre-trained networks.
    Supports multiple backbone architectures.
    """

    def __init__(self,
                 backbone: str = 'resnet50',
                 input_shape: Tuple[int, int, int] = (224, 224, 3),
                 num_classes: int = 2,
                 trainable_layers: Optional[int] = None,
                 dropout_rate: float = 0.5):
        """
        Initialize transfer learning model.

        Args:
            backbone: Pre-trained model backbone
            input_shape: Input image shape
            num_classes: Number of output classes
            trainable_layers: Number of top layers to make trainable (None = all frozen)
            dropout_rate: Dropout rate for regularization
        """
        super().__init__(name=f"TransferLearning_{backbone}",
                        input_shape=input_shape,
                        num_classes=num_classes)
        self.backbone = backbone.lower()
        self.trainable_layers = trainable_layers
        self.dropout_rate = dropout_rate
        self.base_model = None

        # Supported backbones
        self.backbone_mapping = {
            'resnet50': ResNet50,
            'vgg16': VGG16,
            'inceptionv3': InceptionV3,
            'efficientnetb0': EfficientNetB0,
            'mobilenetv2': MobileNetV2
        }

        if self.backbone not in self.backbone_mapping:
            raise ValueError(f"Unsupported backbone: {backbone}. "
                           f"Supported: {list(self.backbone_mapping.keys())}")

    def _get_base_model(self) -> keras.Model:
        """
        Get the pre-trained base model.

        Returns:
            Pre-trained base model
        """
        backbone_class = self.backbone_mapping[self.backbone]

        # Adjust input shape for different models
        input_shape = self.input_shape

        if self.backbone == 'inceptionv3' and input_shape[0] < 75:
            input_shape = (75, 75, 3)
        elif self.backbone == 'efficientnetb0':
            # EfficientNetB0 works best with standard ImageNet size
            # Use 224x224 to avoid shape mismatch issues with pre-trained weights
            input_shape = (224, 224, 3)

        # For EfficientNetB0, handle potential shape mismatch issues
        if self.backbone == 'efficientnetb0':
            try:
                base_model = backbone_class(
                    weights='imagenet',
                    include_top=False,
                    input_shape=input_shape
                )
            except Exception as e:
                print(f"Warning: EfficientNetB0 shape mismatch, creating without pre-trained weights")
                # Create model without pre-trained weights to avoid shape mismatch
                base_model = backbone_class(
                    weights=None,
                    include_top=False,
                    input_shape=input_shape
                )
        else:
            base_model = backbone_class(
                weights='imagenet',
                include_top=False,
                input_shape=input_shape
            )

        return base_model

    def build_model(self) -> keras.Model:
        """
        Build transfer learning model.

        Returns:
            Keras model
        """
        # Get base model
        self.base_model = self._get_base_model()

        # Freeze base model layers
        self.base_model.trainable = False

        # Make top layers trainable if specified
        if self.trainable_layers is not None:
            self.base_model.trainable = True
            # Freeze all layers except the top ones
            for layer in self.base_model.layers[:-self.trainable_layers]:
                layer.trainable = False

        # Build complete model
        inputs = keras.Input(shape=self.input_shape)

        # Handle EfficientNetB0 input resizing if needed
        if self.backbone == 'efficientnetb0' and self.input_shape != (224, 224, 3):
            # Resize input to match EfficientNetB0 expected size (224x224)
            x = layers.Resizing(224, 224)(inputs)
        else:
            x = inputs

        # Preprocess input based on backbone
        x = self._preprocess_input(x)

        # Pass through base model
        x = self.base_model(x, training=False)

        # Add classification head
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.BatchNormalization()(x)

        # First dense layer
        x = layers.Dense(512, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout_rate)(x)

        # Second dense layer
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout_rate / 2)(x)

        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)

        model = keras.Model(inputs=inputs, outputs=outputs, name=self.name)

        return model

    def _preprocess_input(self, x):
        """
        Apply backbone-specific preprocessing.

        Args:
            x: Input tensor

        Returns:
            Preprocessed tensor
        """
        if self.backbone == 'resnet50':
            return keras.applications.resnet50.preprocess_input(x)
        elif self.backbone == 'vgg16':
            return keras.applications.vgg16.preprocess_input(x)
        elif self.backbone == 'inceptionv3':
            return keras.applications.inception_v3.preprocess_input(x)
        elif self.backbone == 'efficientnetb0':
            # EfficientNet expects float32 input in range [0, 255]
            # Convert from [0, 1] to [0, 255] and apply preprocessing
            x = layers.Lambda(lambda x: tf.cast(x * 255.0, tf.float32))(x)
            return layers.Lambda(lambda x: keras.applications.efficientnet.preprocess_input(x))(x)
        elif self.backbone == 'mobilenetv2':
            return keras.applications.mobilenet_v2.preprocess_input(x)
        else:
            # Default normalization
            return tf.cast(x, tf.float32) / 255.0

    def get_preprocessing_function(self):
        """
        Get preprocessing function for transfer learning model.

        Returns:
            Preprocessing function
        """
        def preprocess(image):
            """Apply backbone-specific preprocessing."""
            # Convert to float32 and ensure correct range
            image = tf.cast(image, tf.float32)

            if self.backbone in ['resnet50', 'vgg16']:
                # These models expect [0, 255] range
                if tf.reduce_max(image) <= 1.0:
                    image = image * 255.0
                return image
            elif self.backbone in ['inceptionv3', 'efficientnetb0', 'mobilenetv2']:
                # These models expect [-1, 1] or [0, 1] range
                if tf.reduce_max(image) > 1.0:
                    image = image / 255.0
                return image
            else:
                # Default normalization to [0, 1]
                if tf.reduce_max(image) > 1.0:
                    image = image / 255.0
                return image

        return preprocess

    def unfreeze_top_layers(self, num_layers: int):
        """
        Unfreeze top layers for fine-tuning.

        Args:
            num_layers: Number of top layers to unfreeze
        """
        if self.base_model is None:
            raise ValueError("Model must be built before unfreezing layers")

        self.base_model.trainable = True

        # Freeze all layers except the top ones
        for layer in self.base_model.layers[:-num_layers]:
            layer.trainable = False

        print(f"Unfroze top {num_layers} layers of {self.backbone}")

    def freeze_all_layers(self):
        """Freeze all base model layers."""
        if self.base_model is None:
            raise ValueError("Model must be built before freezing layers")

        self.base_model.trainable = False
        print(f"Froze all layers of {self.backbone}")


class EnsembleTransferModel(BaseModel):
    """
    Ensemble model combining multiple transfer learning models.
    """

    def __init__(self,
                 backbones: list = ['resnet50', 'efficientnetb0'],
                 input_shape: Tuple[int, int, int] = (224, 224, 3),
                 num_classes: int = 2,
                 weights: Optional[list] = None):
        """
        Initialize ensemble transfer learning model.

        Args:
            backbones: List of backbone architectures
            input_shape: Input image shape
            num_classes: Number of output classes
            weights: Optional weights for ensemble averaging
        """
        super().__init__(name="EnsembleTransfer",
                        input_shape=input_shape,
                        num_classes=num_classes)
        self.backbones = backbones
        self.weights = weights or [1.0 / len(backbones)] * len(backbones)
        self.base_models = []

    def build_model(self) -> keras.Model:
        """
        Build ensemble model.

        Returns:
            Keras model
        """
        inputs = keras.Input(shape=self.input_shape)
        outputs = []

        for i, backbone in enumerate(self.backbones):
            # Create individual transfer learning model
            transfer_model = TransferLearningModel(
                backbone=backbone,
                input_shape=self.input_shape,
                num_classes=self.num_classes
            )

            # Build the model
            individual_model = transfer_model.build_model()
            self.base_models.append(individual_model)

            # Get output for this model
            model_output = individual_model(inputs)
            outputs.append(model_output)

        # Weighted average of outputs
        if len(outputs) == 1:
            ensemble_output = outputs[0]
        else:
            # Apply weights and average
            weighted_outputs = [
                layers.Lambda(lambda x, w=weight: x * w)(output)
                for output, weight in zip(outputs, self.weights)
            ]
            ensemble_output = layers.Add()(weighted_outputs)

        model = keras.Model(inputs=inputs, outputs=ensemble_output, name=self.name)

        return model

    def get_preprocessing_function(self):
        """
        Get preprocessing function for ensemble model.

        Returns:
            Preprocessing function (uses first backbone's preprocessing)
        """
        # Use the first backbone's preprocessing
        first_model = TransferLearningModel(backbone=self.backbones[0])
        return first_model.get_preprocessing_function()


# Register models with factory
ModelFactory.register_model("resnet50", lambda **kwargs: TransferLearningModel(backbone='resnet50', **kwargs))
ModelFactory.register_model("vgg16", lambda **kwargs: TransferLearningModel(backbone='vgg16', **kwargs))
ModelFactory.register_model("inceptionv3", lambda **kwargs: TransferLearningModel(backbone='inceptionv3', **kwargs))
ModelFactory.register_model("efficientnetb0", lambda **kwargs: TransferLearningModel(backbone='efficientnetb0', **kwargs))
ModelFactory.register_model("mobilenetv2", lambda **kwargs: TransferLearningModel(backbone='mobilenetv2', **kwargs))
ModelFactory.register_model("ensemble", EnsembleTransferModel)

