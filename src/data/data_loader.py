"""
Data loading utilities following Single Responsibility Principle.
"""

import os
import tensorflow as tf
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Dict, Optional
import numpy as np
from sklearn.model_selection import train_test_split

from config.config import Config


class DataLoader:
    """
    Responsible for loading and organizing dataset files.
    Follows Single Responsibility Principle.
    """

    def __init__(self, dataset_path: str, fruit_types: List[str] = None):
        """
        Initialize data loader.

        Args:
            dataset_path: Path to the dataset directory
            fruit_types: List of fruit types to load (None for all)
        """
        self.dataset_path = Path(dataset_path)
        self.fruit_types = fruit_types or Config.FRUIT_TYPES
        self.class_labels = Config.CLASS_LABELS

        # Validate dataset path
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    def get_file_paths_and_labels(self, fruit_type: str) -> Tuple[List[str], List[str]]:
        """
        Get file paths and labels for a specific fruit type.

        Args:
            fruit_type: Name of the fruit type

        Returns:
            Tuple of (file_paths, labels)
        """
        file_paths = []
        labels = []

        for class_label in self.class_labels:
            # Create directory name (e.g., "Apple__Healthy", "Apple__Rotten")
            dir_name = f"{fruit_type}__{class_label}"
            class_dir = self.dataset_path / dir_name

            if not class_dir.exists():
                print(f"Warning: Directory not found: {class_dir}")
                continue

            # Get all image files in the directory
            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.webp', '*.JPG']
            class_files = []

            for ext in image_extensions:
                class_files.extend(class_dir.glob(ext))

            # Add to lists
            file_paths.extend([str(f) for f in class_files])
            labels.extend([class_label] * len(class_files))

            print(f"Found {len(class_files)} images for {fruit_type} - {class_label}")

        return file_paths, labels

    def create_dataframe(self, fruit_types: List[str] = None) -> pd.DataFrame:
        """
        Create a pandas DataFrame with file paths and labels.

        Args:
            fruit_types: List of fruit types to include

        Returns:
            DataFrame with columns: filepath, label, fruit_type
        """
        if fruit_types is None:
            fruit_types = self.fruit_types

        all_data = []

        for fruit_type in fruit_types:
            file_paths, labels = self.get_file_paths_and_labels(fruit_type)

            for filepath, label in zip(file_paths, labels):
                all_data.append({
                    'filepath': filepath,
                    'label': label,
                    'fruit_type': fruit_type
                })

        df = pd.DataFrame(all_data)

        # Print dataset statistics
        print("\nDataset Statistics:")
        print(f"Total images: {len(df)}")
        print("\nBy fruit type:")
        print(df['fruit_type'].value_counts())
        print("\nBy label:")
        print(df['label'].value_counts())
        print("\nBy fruit type and label:")
        print(df.groupby(['fruit_type', 'label']).size().unstack(fill_value=0))

        return df

    def split_data(self,
                   df: pd.DataFrame,
                   test_size: float = 0.2,
                   val_size: float = 0.2,
                   stratify_column: str = 'label',
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets.

        Args:
            df: DataFrame with file paths and labels
            test_size: Size of test set
            val_size: Size of validation set (from remaining data)
            stratify_column: Column to use for stratification
            random_state: Random seed

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        # First split: separate test set
        train_val_df, test_df = train_test_split(
            df,
            test_size=test_size,
            stratify=df[stratify_column],
            random_state=random_state
        )

        # Second split: separate train and validation from remaining data
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_size,
            stratify=train_val_df[stratify_column],
            random_state=random_state
        )

        print(f"\nData split:")
        print(f"Train: {len(train_df)} images")
        print(f"Validation: {len(val_df)} images")
        print(f"Test: {len(test_df)} images")

        return train_df, val_df, test_df

    def get_class_weights(self, df: pd.DataFrame) -> Dict[int, float]:
        """
        Calculate class weights for handling imbalanced datasets.

        Args:
            df: DataFrame with labels

        Returns:
            Dictionary mapping class indices to weights
        """
        from sklearn.utils.class_weight import compute_class_weight

        # Get unique labels and their counts
        label_counts = df['label'].value_counts()
        labels = df['label'].values

        # Compute class weights
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(labels),
            y=labels
        )

        # Map labels to indices
        label_to_index = {label: idx for idx, label in enumerate(self.class_labels)}
        class_weight_dict = {}

        for label, weight in zip(np.unique(labels), class_weights):
            class_weight_dict[label_to_index[label]] = weight

        print(f"\nClass weights: {class_weight_dict}")
        return class_weight_dict


class ImagePathDataset:
    """
    Dataset class for handling image paths and creating TensorFlow datasets.
    Follows Single Responsibility Principle.
    """

    def __init__(self,
                 file_paths: List[str],
                 labels: List[str],
                 class_names: List[str],
                 image_size: Tuple[int, int] = (224, 224),
                 num_channels: int = 3):
        """
        Initialize dataset.

        Args:
            file_paths: List of image file paths
            labels: List of corresponding labels
            class_names: List of class names
            image_size: Target image size
            num_channels: Number of image channels
        """
        self.file_paths = file_paths
        self.labels = labels
        self.class_names = class_names
        self.image_size = image_size
        self.num_channels = num_channels

        # Convert string labels to indices
        self.label_to_index = {label: idx for idx, label in enumerate(class_names)}
        self.label_indices = [self.label_to_index[label] for label in labels]

    def _parse_image(self, filepath: str, label: int) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Parse a single image file.

        Args:
            filepath: Path to image file
            label: Numeric label

        Returns:
            Tuple of (image, label)
        """
        # Read image file
        image = tf.io.read_file(filepath)

        # Decode image (handles different formats)
        image = tf.image.decode_image(image, channels=self.num_channels, expand_animations=False)

        # Convert to float32
        image = tf.cast(image, tf.float32)

        # Resize image
        image = tf.image.resize(image, self.image_size)

        # Ensure shape is set correctly
        image.set_shape([*self.image_size, self.num_channels])

        # Convert label to one-hot encoding
        label = tf.one_hot(label, depth=len(self.class_names))

        return image, label

    def create_dataset(self,
                      batch_size: int = 32,
                      shuffle: bool = True,
                      repeat: bool = False,
                      prefetch: bool = True) -> tf.data.Dataset:
        """
        Create TensorFlow dataset.

        Args:
            batch_size: Batch size
            shuffle: Whether to shuffle data
            repeat: Whether to repeat dataset
            prefetch: Whether to prefetch data

        Returns:
            TensorFlow dataset
        """
        # Create dataset from file paths and labels
        dataset = tf.data.Dataset.from_tensor_slices((
            self.file_paths,
            self.label_indices
        ))

        # Shuffle if requested
        if shuffle:
            dataset = dataset.shuffle(buffer_size=len(self.file_paths))

        # Parse images
        dataset = dataset.map(
            self._parse_image,
            num_parallel_calls=tf.data.AUTOTUNE
        )

        # Repeat if requested
        if repeat:
            dataset = dataset.repeat()

        # Batch data
        dataset = dataset.batch(batch_size)

        # Prefetch for performance
        if prefetch:
            dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

    def get_sample_batch(self, batch_size: int = 8) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Get a sample batch for testing.

        Args:
            batch_size: Size of sample batch

        Returns:
            Tuple of (images, labels)
        """
        dataset = self.create_dataset(batch_size=batch_size, shuffle=True)
        return next(iter(dataset))

