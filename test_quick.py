#!/usr/bin/env python3
"""
Quick test script for fruit disease detection system.
Tests the complete pipeline with small datasets and minimal epochs.
"""

import os
import sys
import time
from pathlib import Path

# Add parent directory to path to find config module
sys.path.append(str(Path(__file__).parent))

from config.config import TestConfig
from src.main import FruitDiseaseDetectionSystem


def main():
    """Run quick test with minimal configuration."""
    print("="*60)
    print("QUICK TEST - FRUIT DISEASE DETECTION SYSTEM")
    print("="*60)
    print("Configuration:")
    print(f"- Fruit types: {TestConfig.FRUIT_TYPES}")
    print(f"- Batch size: {TestConfig.BATCH_SIZE}")
    print(f"- Epochs: {TestConfig.EPOCHS}")
    print(f"- Image size: {TestConfig.IMAGE_SIZE}")
    print(f"- Models: CNN only (for speed)")
    print("="*60)

    start_time = time.time()

    try:
        # Initialize system with test configuration
        system = FruitDiseaseDetectionSystem(
            config_type='test',
            fruit_types=TestConfig.FRUIT_TYPES,
            models_to_train=['cnn']  # Only CNN for speed
        )

        # Override config with TestConfig
        system.config = TestConfig()
        system.config.create_directories()

        print(f"\nStarting quick test...")
        print(f"Expected dataset size: ~{len(TestConfig.FRUIT_TYPES) * 2} classes")
        print(f"Expected images per epoch: ~{TestConfig.BATCH_SIZE * 5} (batch_size * 5)")

        # Run complete pipeline
        result = system.run_complete_pipeline()

        end_time = time.time()
        duration = end_time - start_time

        print("\n" + "="*60)
        print("QUICK TEST COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Total time: {duration:.2f} seconds")
        print(f"Results saved in: {system.config.RESULTS_PATH}")
        print(f"Models saved in: {system.config.MODELS_SAVE_PATH}")

        # Print summary
        if result and 'best_model' in result and result['best_model']:
            best = result['best_model']
            print(f"\nBest model: {best['name']}")
            print(f"Accuracy: {best['accuracy']:.4f}")
            print(f"Precision: {best['precision']:.4f}")
            print(f"Recall: {best['recall']:.4f}")
            print(f"F1-Score: {best['f1_score']:.4f}")

        return True

    except Exception as e:
        end_time = time.time()
        duration = end_time - start_time

        print(f"\n❌ Quick test failed after {duration:.2f} seconds")
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
