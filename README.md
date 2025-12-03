# Fruit Disease Detection System

A comprehensive machine learning system for detecting diseases in fruits and vegetables using deep learning techniques. The system implements multiple CNN architectures and transfer learning models to classify fruits as healthy or diseased.

## 🌟 Features

- **Multiple Model Architectures**: Custom CNN, Improved CNN with residual connections, Transfer Learning (ResNet50, EfficientNet, etc.), and Ensemble models
- **Robust Data Pipeline**: Automated data loading, preprocessing, and augmentation
- **Comprehensive Evaluation**: Detailed metrics, visualizations, and interactive dashboards
- **SOLID Design Principles**: Clean, maintainable, and extensible code architecture
- **Design Patterns**: Factory, Strategy, Observer, Template Method, and Facade patterns
- **Extensive Testing**: Unit tests for all components
- **Flexible Configuration**: Development and production configurations

## 📁 Project Structure

```
romik_diploma/
├── src/
│   ├── data/                   # Data loading and preprocessing
│   │   ├── data_loader.py      # Dataset loading utilities
│   │   ├── preprocessor.py     # Image preprocessing and augmentation
│   │   └── __init__.py
│   ├── models/                 # Model implementations
│   │   ├── base_model.py       # Abstract base model and factory
│   │   ├── cnn_model.py        # Custom CNN implementations
│   │   ├── transfer_learning_model.py  # Transfer learning models
│   │   └── __init__.py
│   ├── training/               # Training pipeline
│   │   ├── trainer.py          # Training orchestration
│   │   └── __init__.py
│   ├── evaluation/             # Model evaluation and visualization
│   │   ├── metrics.py          # Evaluation metrics
│   │   ├── visualizer.py       # Visualization utilities
│   │   └── __init__.py
│   ├── utils/                  # Utility functions
│   │   └── __init__.py
│   └── main.py                 # Main application entry point
├── config/
│   ├── config.py               # Configuration management
│   └── __init__.py
├── tests/                      # Comprehensive test suite
│   ├── test_data.py            # Data pipeline tests
│   ├── test_models.py          # Model tests
│   ├── test_training.py        # Training tests
│   └── __init__.py
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd romik_diploma

# Install dependencies
pip install -r requirements.txt
```

### 2. Dataset Structure

Ensure your dataset follows this structure:
```
Fruit And Vegetable Diseases Dataset/
├── Apple__Healthy/
├── Apple__Rotten/
├── Banana__Healthy/
├── Banana__Rotten/
└── ... (other fruits)
```

### 3. Basic Usage

#### Run Complete Pipeline
```bash
python src/main.py
```

#### Development Mode (Faster Training)
```bash
python src/main.py --config development
```

#### Production Mode (Full Training)
```bash
python src/main.py --config production
```

#### Specific Fruits and Models
```bash
python src/main.py --fruits Apple Banana --models cnn resnet50
```

#### Data Analysis Only
```bash
python src/main.py --data-only
```

### 4. Command Line Options

```bash
python src/main.py --help
```

Options:
- `--config`: Configuration type (`development` or `production`)
- `--fruits`: Specific fruit types to include
- `--models`: Models to train (`cnn`, `improved_cnn`, `resnet50`, `efficientnetb0`, `ensemble`)
- `--data-only`: Only analyze data without training
- `--train-only`: Only train models without evaluation

## 🏗️ Architecture

### Design Patterns Used

1. **Strategy Pattern**: Different model implementations that can be swapped
2. **Factory Pattern**: Model creation through centralized factory
3. **Observer Pattern**: Training callbacks for monitoring
4. **Template Method**: Training pipeline with customizable steps
5. **Facade Pattern**: Main application coordinating all components

### SOLID Principles

1. **Single Responsibility**: Each class has one clear purpose
2. **Open/Closed**: Easy to extend with new models without modifying existing code
3. **Liskov Substitution**: All models implement the same interface
4. **Interface Segregation**: Separate interfaces for different functionalities
5. **Dependency Inversion**: Depend on abstractions, not concrete implementations

## 🤖 Available Models

### 1. Custom CNN
- Basic convolutional neural network
- 4 convolutional blocks with batch normalization
- Global average pooling and dense layers

### 2. Improved CNN
- Enhanced architecture with residual connections
- Channel attention mechanisms
- Better gradient flow for deeper networks

### 3. Transfer Learning Models
- **ResNet50**: Deep residual network
- **EfficientNetB0**: Efficient compound scaling
- **VGG16**: Classic CNN architecture
- **InceptionV3**: Inception modules
- **MobileNetV2**: Lightweight for mobile deployment

### 4. Ensemble Model
- Combines multiple transfer learning models
- Weighted averaging of predictions
- Improved robustness and accuracy

## 📊 Evaluation Metrics

The system provides comprehensive evaluation including:

- **Basic Metrics**: Accuracy, Precision, Recall, F1-Score, AUC
- **Per-Class Metrics**: Individual performance for each class
- **Confusion Matrices**: Visual representation of classification results
- **ROC Curves**: Receiver Operating Characteristic analysis
- **Precision-Recall Curves**: Precision vs Recall analysis
- **Training History**: Loss and accuracy over epochs
- **Interactive Dashboard**: Web-based visualization

## 🔧 Configuration

### Development Configuration
- Faster training with fewer epochs
- Smaller batch sizes for quick iteration
- Debug mode enabled

### Production Configuration
- Full training with all epochs
- Optimized batch sizes
- All augmentations enabled

### Custom Configuration
Modify `config/config.py` to customize:
- Image sizes and batch sizes
- Training parameters
- Model architectures
- Data augmentation settings

## 📈 Results

After training, results are saved in:
- `results/`: Evaluation reports, comparisons, and visualizations
- `saved_models/`: Trained model files
- `logs/`: TensorBoard logs and training history

### Generated Outputs
1. **Model Comparison Chart**: Radar chart comparing all models
2. **Confusion Matrices**: For each trained model
3. **ROC Curves**: Model performance comparison
4. **Training History**: Loss and accuracy plots
5. **Interactive Dashboard**: HTML dashboard with all metrics
6. **Dataset Analysis**: Distribution and balance analysis

## 🧪 Testing

Run the comprehensive test suite:

```bash
# Run all tests
pytest tests/

# Run specific test files
pytest tests/test_models.py
pytest tests/test_data.py
pytest tests/test_training.py

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

### Test Coverage
- Data loading and preprocessing
- Model architectures and compilation
- Training pipeline functionality
- Evaluation metrics and visualization
- Integration tests for complete pipeline

## 🔍 Data Preprocessing

### Augmentation Techniques
- Horizontal and vertical flips
- Random rotations and crops
- Brightness and contrast adjustments
- Hue and saturation modifications
- Gaussian blur and noise
- Elastic transformations
- Cutout and dropout

### Preprocessing Pipeline
1. **Loading**: Efficient image loading from directories
2. **Resizing**: Consistent image dimensions
3. **Augmentation**: Training-time data augmentation
4. **Normalization**: Pixel value normalization
5. **Batching**: Efficient batch processing

## 🎯 Supported Fruits

The system supports classification for:
- Apple
- Banana
- Bell Pepper
- Carrot
- Cucumber
- Grape
- Guava
- Jujube
- Mango
- Orange
- Pomegranate
- Potato
- Strawberry
- Tomato

Each fruit has healthy and diseased/rotten classes.

## ⚡ Performance Tips

1. **GPU Acceleration**: Ensure CUDA is properly installed for GPU training
2. **Batch Size**: Adjust based on available memory
3. **Data Preprocessing**: Use TensorFlow augmentation for better performance
4. **Model Selection**: Start with lighter models for quick prototyping
5. **Early Stopping**: Configured to prevent overfitting

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes following SOLID principles
4. Add comprehensive tests
5. Update documentation
6. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- TensorFlow team for the deep learning framework
- Keras team for the high-level API
- scikit-learn for evaluation metrics
- OpenCV for image processing utilities

## 📞 Support

For questions or issues:
1. Check the documentation
2. Run the test suite to verify installation
3. Create an issue with detailed description
4. Include system information and error logs

