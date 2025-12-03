"""
Configuration settings for the fruit disease detection system.
"""

import os
from pathlib import Path

class Config:
    """Base configuration class."""

    # Data paths
    PROJECT_ROOT = Path(__file__).parent.parent
    DATASET_PATH = PROJECT_ROOT / "Fruit And Vegetable Diseases Dataset"
    MODELS_SAVE_PATH = PROJECT_ROOT / "saved_models"
    RESULTS_PATH = PROJECT_ROOT / "results"
    LOGS_PATH = PROJECT_ROOT / "logs"

    # Data preprocessing
    IMAGE_SIZE = (224, 224)
    BATCH_SIZE = 32
    VALIDATION_SPLIT = 0.2
    TEST_SPLIT = 0.1

    # Training parameters
    EPOCHS = 50
    LEARNING_RATE = 0.001
    EARLY_STOPPING_PATIENCE = 10
    REDUCE_LR_PATIENCE = 5

    # Model parameters
    NUM_CLASSES = 2  # healthy vs rotten
    RANDOM_SEED = 42

    # Fruit types available in dataset
    FRUIT_TYPES = [
        'Apple', 'Banana', 'Bellpepper', 'Carrot', 'Cucumber',
        'Grape', 'Guava', 'Jujube', 'Mango', 'Orange',
        'Pomegranate', 'Potato', 'Strawberry', 'Tomato'
    ]

    # Class labels
    CLASS_LABELS = ['Healthy', 'Rotten']

    @classmethod
    def create_directories(cls):
        """Create necessary directories if they don't exist."""
        directories = [
            cls.MODELS_SAVE_PATH,
            cls.RESULTS_PATH,
            cls.LOGS_PATH
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


class DevelopmentConfig(Config):
    """Development configuration."""
    DEBUG = True
    BATCH_SIZE = 16
    EPOCHS = 5


class ProductionConfig(Config):
    """Production configuration."""
    DEBUG = False
    BATCH_SIZE = 64
    EPOCHS = 100


class TestConfig(Config):
    """Test configuration for quick testing with small datasets."""
    DEBUG = True
    BATCH_SIZE = 4  # Small batch size for quick testing
    EPOCHS = 2  # Very few epochs for quick testing

    # Use only a few fruit types for quick testing
    FRUIT_TYPES = ['Apple', 'Banana']  # Only 2 fruit types

    # Smaller image size for faster processing
    IMAGE_SIZE = (128, 128)

    # Smaller validation and test splits
    VALIDATION_SPLIT = 0.3
    TEST_SPLIT = 0.2


# Default configuration
config = DevelopmentConfig()

