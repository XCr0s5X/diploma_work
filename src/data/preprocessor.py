"""
Data preprocessing and augmentation utilities.
"""

import tensorflow as tf
import albumentations as A
import numpy as np
from typing import Tuple, Optional, Callable
import cv2

from config.config import Config


class ImagePreprocessor:
    """
    Handles image preprocessing and augmentation.
    Follows Single Responsibility Principle.
    """

    def __init__(self,
                 image_size: Tuple[int, int] = (224, 224),
                 augmentation_level: str = 'medium'):
        """
        Initialize preprocessor.

        Args:
            image_size: Target image size
            augmentation_level: Level of augmentation ('light', 'medium', 'heavy')
        """
        self.image_size = image_size
        self.augmentation_level = augmentation_level

        # Create augmentation pipelines
        self.train_augmentation = self._create_augmentation_pipeline(training=True)
        self.val_augmentation = self._create_augmentation_pipeline(training=False)

    def _create_augmentation_pipeline(self, training: bool = True) -> A.Compose:
        """
        Create albumentations augmentation pipeline.

        Args:
            training: Whether this is for training (with augmentations) or validation

        Returns:
            Albumentations composition
        """
        if not training:
            # Validation/test pipeline - only basic preprocessing
            return A.Compose([
                A.Resize(height=self.image_size[0], width=self.image_size[1], p=1.0),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], p=1.0)
            ])

        # Training pipeline with augmentations
        augmentations = [
            A.Resize(height=self.image_size[0], width=self.image_size[1], p=1.0),
        ]

        # Add augmentations based on level
        if self.augmentation_level in ['light', 'medium', 'heavy']:
            augmentations.extend([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.RandomRotate90(p=0.3),
            ])

        if self.augmentation_level in ['medium', 'heavy']:
            augmentations.extend([
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                A.HueSaturationValue(
                    hue_shift_limit=20,
                    sat_shift_limit=30,
                    val_shift_limit=20,
                    p=0.5
                ),
                A.OneOf([
                    A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                    A.MotionBlur(blur_limit=(3, 7), p=1.0),
                    A.MedianBlur(blur_limit=(3, 7), p=1.0)
                ], p=0.3),
                A.RandomGamma(gamma_limit=(80, 120), p=0.3),
            ])

        if self.augmentation_level == 'heavy':
            augmentations.extend([
                A.OneOf([
                    A.GridDistortion(num_steps=5, distort_limit=0.3, p=1.0),
                    A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=1.0),
                    A.OpticalDistortion(distort_limit=0.3, shift_limit=0.1, p=1.0)
                ], p=0.3),
                A.CoarseDropout(
                    max_holes=8,
                    max_height=32,
                    max_width=32,
                    min_holes=1,
                    min_height=8,
                    min_width=8,
                    fill_value=0,
                    p=0.3
                ),
                A.RandomShadow(
                    shadow_roi=(0, 0.5, 1, 1),
                    num_shadows_lower=1,
                    num_shadows_upper=2,
                    shadow_dimension=5,
                    p=0.3
                ),
            ])

        # Always normalize at the end
        augmentations.append(
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], p=1.0)
        )

        return A.Compose(augmentations)

    def augment_image(self, image: np.ndarray, training: bool = True) -> np.ndarray:
        """
        Apply augmentation to a single image.

        Args:
            image: Input image as numpy array
            training: Whether to apply training augmentations

        Returns:
            Augmented image
        """
        # Ensure image is in correct format (uint8)
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)

        # Apply augmentation
        pipeline = self.train_augmentation if training else self.val_augmentation
        augmented = pipeline(image=image)

        return augmented['image']

    def create_tf_augmentation_function(self, training: bool = True) -> Callable:
        """
        Create TensorFlow function for augmentation.

        Args:
            training: Whether to apply training augmentations

        Returns:
            TensorFlow function
        """
        def tf_augment(image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
            """TensorFlow wrapper for augmentation."""
            # Convert to numpy and apply augmentation
            def py_augment(img):
                img_np = img.numpy()
                # Ensure correct format
                if img_np.max() <= 1.0:
                    img_np = (img_np * 255).astype(np.uint8)
                else:
                    img_np = img_np.astype(np.uint8)

                # Apply augmentation
                augmented = self.augment_image(img_np, training=training)
                return augmented.astype(np.float32)

            # Use py_function to apply numpy augmentation
            augmented_image = tf.py_function(
                func=py_augment,
                inp=[image],
                Tout=tf.float32
            )

            # Set shape
            augmented_image.set_shape([*self.image_size, 3])

            return augmented_image, label

        return tf_augment


class TensorFlowAugmentor:
    """
    Native TensorFlow augmentation for faster training.
    Alternative to albumentations for better performance.
    """

    def __init__(self,
                 image_size: Tuple[int, int] = (224, 224),
                 augmentation_strength: float = 0.5):
        """
        Initialize TensorFlow augmentor.

        Args:
            image_size: Target image size
            augmentation_strength: Strength of augmentations (0.0 to 1.0)
        """
        self.image_size = image_size
        self.strength = augmentation_strength

    def augment_training(self, image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Apply training augmentations using TensorFlow operations.

        Args:
            image: Input image tensor
            label: Label tensor

        Returns:
            Augmented image and label
        """
        # Random horizontal flip
        image = tf.image.random_flip_left_right(image)

        # Random rotation
        if self.strength > 0.3:
            angle = tf.random.uniform([], -0.2, 0.2) * self.strength
            image = self._rotate_image(image, angle)

        # Random brightness and contrast
        image = tf.image.random_brightness(image, max_delta=0.2 * self.strength)
        image = tf.image.random_contrast(image, lower=1-0.2*self.strength, upper=1+0.2*self.strength)

        # Random hue and saturation
        if self.strength > 0.2:
            image = tf.image.random_hue(image, max_delta=0.1 * self.strength)
            image = tf.image.random_saturation(image, lower=1-0.3*self.strength, upper=1+0.3*self.strength)

        # Random crop and resize
        if self.strength > 0.4:
            crop_size = tf.random.uniform([], 0.8, 1.0)
            crop_h = tf.cast(tf.cast(self.image_size[0], tf.float32) * crop_size, tf.int32)
            crop_w = tf.cast(tf.cast(self.image_size[1], tf.float32) * crop_size, tf.int32)
            image = tf.image.random_crop(image, [crop_h, crop_w, 3])
            image = tf.image.resize(image, self.image_size)

        # Clip values to valid range
        image = tf.clip_by_value(image, 0.0, 1.0)

        return image, label

    def augment_validation(self, image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Apply validation preprocessing (no augmentation).

        Args:
            image: Input image tensor
            label: Label tensor

        Returns:
            Preprocessed image and label
        """
        # Only ensure correct size and normalize
        image = tf.image.resize(image, self.image_size)
        image = tf.clip_by_value(image, 0.0, 1.0)

        return image, label

    def _rotate_image(self, image: tf.Tensor, angle: tf.Tensor) -> tf.Tensor:
        """
        Rotate image by given angle.

        Args:
            image: Input image
            angle: Rotation angle in radians

        Returns:
            Rotated image
        """
        # Get image dimensions
        shape = tf.shape(image)
        height, width = shape[0], shape[1]

        # Create rotation matrix
        cos_val = tf.cos(angle)
        sin_val = tf.sin(angle)

        # Center coordinates
        cx = tf.cast(width, tf.float32) / 2
        cy = tf.cast(height, tf.float32) / 2

        # Rotation transformation matrix
        transform = [cos_val, -sin_val, (-cos_val + sin_val) * cx + cx,
                    sin_val, cos_val, (-sin_val - cos_val) * cy + cy,
                    0.0, 0.0]

        # Apply transformation
        image = tf.expand_dims(image, 0)  # Add batch dimension
        rotated = tf.raw_ops.ImageProjectiveTransformV3(
            images=image,
            transforms=tf.expand_dims(transform, 0),
            output_shape=tf.shape(image)[1:3],
            fill_mode='REFLECT',
            interpolation='BILINEAR'
        )

        return tf.squeeze(rotated, 0)  # Remove batch dimension


class DatasetBuilder:
    """
    Builds complete TensorFlow datasets with preprocessing.
    Follows Open/Closed Principle - can be extended for different preprocessing strategies.
    """

    def __init__(self,
                 preprocessor: ImagePreprocessor,
                 use_tf_augmentation: bool = False):
        """
        Initialize dataset builder.

        Args:
            preprocessor: Image preprocessor instance
            use_tf_augmentation: Whether to use TensorFlow native augmentation
        """
        self.preprocessor = preprocessor
        self.use_tf_augmentation = use_tf_augmentation

        if use_tf_augmentation:
            self.tf_augmentor = TensorFlowAugmentor(
                image_size=preprocessor.image_size
            )

    def build_dataset(self,
                     dataset: tf.data.Dataset,
                     training: bool = True,
                     batch_size: int = 32,
                     shuffle: bool = True,
                     repeat: bool = False) -> tf.data.Dataset:
        """
        Build complete dataset with preprocessing.

        Args:
            dataset: Base dataset
            training: Whether this is training data
            batch_size: Batch size
            shuffle: Whether to shuffle
            repeat: Whether to repeat dataset

        Returns:
            Processed dataset
        """
        # Shuffle if requested
        if shuffle and training:
            dataset = dataset.shuffle(buffer_size=1000)

        # Apply augmentation
        if self.use_tf_augmentation:
            if training:
                dataset = dataset.map(
                    self.tf_augmentor.augment_training,
                    num_parallel_calls=tf.data.AUTOTUNE
                )
            else:
                dataset = dataset.map(
                    self.tf_augmentor.augment_validation,
                    num_parallel_calls=tf.data.AUTOTUNE
                )
        else:
            # Use albumentations
            augment_fn = self.preprocessor.create_tf_augmentation_function(training)
            dataset = dataset.map(
                augment_fn,
                num_parallel_calls=tf.data.AUTOTUNE
            )

        # Repeat if requested
        if repeat:
            dataset = dataset.repeat()

        # Batch
        dataset = dataset.batch(batch_size)

        # Prefetch for performance
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

