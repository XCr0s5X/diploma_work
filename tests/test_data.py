"""
Tests for data loading and preprocessing components.
"""

import pytest
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
import tempfile
import os
from PIL import Image

# Add src to path
import sys
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from data.data_loader import DataLoader, ImagePathDataset
from data.preprocessor import ImagePreprocessor, TensorFlowAugmentor, DatasetBuilder
from config.config import Config


class TestDataLoader:
    """Test cases for DataLoader class."""

    @pytest.fixture
    def temp_dataset_dir(self):
        """Create temporary dataset directory structure."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            # Create fruit directories
            fruits = ['Apple', 'Banana']
            labels = ['Healthy', 'Rotten']

            for fruit in fruits:
                for label in labels:
                    dir_name = f"{fruit}__{label}"
                    dir_path = temp_path / dir_name
                    dir_path.mkdir(parents=True)

                    # Create dummy images
                    for i in range(5):
                        img = Image.new('RGB', (100, 100), color='red')
                        img.save(dir_path / f"image_{i}.jpg")

            yield str(temp_path)

    def test_data_loader_initialization(self, temp_dataset_dir):
        """Test DataLoader initialization."""
        data_loader = DataLoader(temp_dataset_dir, fruit_types=['Apple', 'Banana'])

        assert data_loader.dataset_path == Path(temp_dataset_dir)
        assert data_loader.fruit_types == ['Apple', 'Banana']
        assert data_loader.class_labels == Config.CLASS_LABELS

    def test_get_file_paths_and_labels(self, temp_dataset_dir):
        """Test getting file paths and labels."""
        data_loader = DataLoader(temp_dataset_dir)

        file_paths, labels = data_loader.get_file_paths_and_labels('Apple')

        assert len(file_paths) == 10  # 5 healthy + 5 rotten
        assert len(labels) == 10
        assert set(labels) == {'Healthy', 'Rotten'}

    def test_create_dataframe(self, temp_dataset_dir):
        """Test dataframe creation."""
        data_loader = DataLoader(temp_dataset_dir, fruit_types=['Apple', 'Banana'])

        df = data_loader.create_dataframe()

        assert len(df) == 20  # 2 fruits × 2 labels × 5 images
        assert set(df.columns) == {'filepath', 'label', 'fruit_type'}
        assert set(df['fruit_type']) == {'Apple', 'Banana'}
        assert set(df['label']) == {'Healthy', 'Rotten'}

    def test_split_data(self, temp_dataset_dir):
        """Test data splitting."""
        data_loader = DataLoader(temp_dataset_dir, fruit_types=['Apple', 'Banana'])
        df = data_loader.create_dataframe()

        train_df, val_df, test_df = data_loader.split_data(
            df, test_size=0.3, val_size=0.3, random_state=42
        )

        assert len(train_df) + len(val_df) + len(test_df) == len(df)
        assert len(test_df) == int(len(df) * 0.3)

    def test_get_class_weights(self, temp_dataset_dir):
        """Test class weights calculation."""
        data_loader = DataLoader(temp_dataset_dir)
        df = data_loader.create_dataframe(['Apple'])

        class_weights = data_loader.get_class_weights(df)

        assert isinstance(class_weights, dict)
        assert len(class_weights) == 2  # Two classes
        assert all(isinstance(k, int) for k in class_weights.keys())
        assert all(isinstance(v, float) for v in class_weights.values())


class TestImagePathDataset:
    """Test cases for ImagePathDataset class."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            # Create sample images
            file_paths = []
            for i in range(4):
                img = Image.new('RGB', (100, 100), color='red' if i < 2 else 'blue')
                img_path = temp_path / f"image_{i}.jpg"
                img.save(img_path)
                file_paths.append(str(img_path))

            labels = ['Healthy', 'Healthy', 'Rotten', 'Rotten']
            class_names = ['Healthy', 'Rotten']

            yield file_paths, labels, class_names

    def test_dataset_initialization(self, sample_data):
        """Test dataset initialization."""
        file_paths, labels, class_names = sample_data

        dataset = ImagePathDataset(
            file_paths=file_paths,
            labels=labels,
            class_names=class_names,
            image_size=(64, 64)
        )

        assert dataset.file_paths == file_paths
        assert dataset.labels == labels
        assert dataset.class_names == class_names
        assert dataset.image_size == (64, 64)
        assert len(dataset.label_indices) == len(labels)

    def test_create_dataset(self, sample_data):
        """Test TensorFlow dataset creation."""
        file_paths, labels, class_names = sample_data

        dataset_obj = ImagePathDataset(
            file_paths=file_paths,
            labels=labels,
            class_names=class_names,
            image_size=(64, 64)
        )

        tf_dataset = dataset_obj.create_dataset(batch_size=2, shuffle=False)

        # Test one batch
        batch = next(iter(tf_dataset))
        images, labels_batch = batch

        assert images.shape == (2, 64, 64, 3)
        assert labels_batch.shape == (2, 2)  # One-hot encoded


class TestImagePreprocessor:
    """Test cases for ImagePreprocessor class."""

    def test_preprocessor_initialization(self):
        """Test preprocessor initialization."""
        preprocessor = ImagePreprocessor(
            image_size=(128, 128),
            augmentation_level='medium'
        )

        assert preprocessor.image_size == (128, 128)
        assert preprocessor.augmentation_level == 'medium'
        assert preprocessor.train_augmentation is not None
        assert preprocessor.val_augmentation is not None

    def test_augment_image(self):
        """Test image augmentation."""
        preprocessor = ImagePreprocessor(image_size=(64, 64))

        # Create sample image
        image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

        # Test training augmentation
        augmented = preprocessor.augment_image(image, training=True)
        assert augmented.shape[:2] == (64, 64)

        # Test validation augmentation
        augmented_val = preprocessor.augment_image(image, training=False)
        assert augmented_val.shape[:2] == (64, 64)

    def test_tf_augmentation_function(self):
        """Test TensorFlow augmentation function."""
        preprocessor = ImagePreprocessor(image_size=(64, 64))

        # Create sample tensor
        image = tf.random.uniform((100, 100, 3), 0, 255, dtype=tf.float32)
        label = tf.one_hot(0, 2)

        augment_fn = preprocessor.create_tf_augmentation_function(training=True)

        augmented_image, augmented_label = augment_fn(image, label)

        assert augmented_image.shape == (64, 64, 3)
        assert tf.reduce_all(augmented_label == label)


class TestTensorFlowAugmentor:
    """Test cases for TensorFlowAugmentor class."""

    def test_augmentor_initialization(self):
        """Test augmentor initialization."""
        augmentor = TensorFlowAugmentor(
            image_size=(128, 128),
            augmentation_strength=0.7
        )

        assert augmentor.image_size == (128, 128)
        assert augmentor.strength == 0.7

    def test_training_augmentation(self):
        """Test training augmentation."""
        augmentor = TensorFlowAugmentor(image_size=(64, 64))

        # Create sample tensors
        image = tf.random.uniform((64, 64, 3), 0, 1, dtype=tf.float32)
        label = tf.one_hot(0, 2)

        aug_image, aug_label = augmentor.augment_training(image, label)

        assert aug_image.shape == (64, 64, 3)
        assert tf.reduce_all(aug_label == label)
        assert tf.reduce_max(aug_image) <= 1.0
        assert tf.reduce_min(aug_image) >= 0.0

    def test_validation_augmentation(self):
        """Test validation augmentation (should be minimal)."""
        augmentor = TensorFlowAugmentor(image_size=(64, 64))

        # Create sample tensors
        image = tf.random.uniform((64, 64, 3), 0, 1, dtype=tf.float32)
        label = tf.one_hot(0, 2)

        aug_image, aug_label = augmentor.augment_validation(image, label)

        assert aug_image.shape == (64, 64, 3)
        assert tf.reduce_all(aug_label == label)


class TestDatasetBuilder:
    """Test cases for DatasetBuilder class."""

    def test_builder_initialization(self):
        """Test builder initialization."""
        preprocessor = ImagePreprocessor()
        builder = DatasetBuilder(
            preprocessor=preprocessor,
            use_tf_augmentation=True
        )

        assert builder.preprocessor == preprocessor
        assert builder.use_tf_augmentation is True
        assert hasattr(builder, 'tf_augmentor')

    def test_build_dataset(self):
        """Test dataset building."""
        preprocessor = ImagePreprocessor(image_size=(64, 64))
        builder = DatasetBuilder(preprocessor, use_tf_augmentation=True)

        # Create sample dataset
        images = tf.random.uniform((10, 64, 64, 3), 0, 1)
        labels = tf.one_hot(tf.random.uniform((10,), 0, 2, dtype=tf.int32), 2)
        dataset = tf.data.Dataset.from_tensor_slices((images, labels))

        built_dataset = builder.build_dataset(
            dataset=dataset,
            training=True,
            batch_size=4,
            shuffle=True
        )

        # Test one batch
        batch = next(iter(built_dataset))
        batch_images, batch_labels = batch

        assert batch_images.shape[0] <= 4  # Batch size
        assert batch_images.shape[1:] == (64, 64, 3)
        assert batch_labels.shape[1] == 2  # Number of classes


if __name__ == "__main__":
    pytest.main([__file__])

