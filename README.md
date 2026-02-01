# Wheat Disease Detection Model - Technical Documentation

## 📋 Project Overview
This project implements a deep learning model for detecting and classifying wheat diseases using transfer learning and convolutional neural networks. The model achieves **93% test accuracy** in identifying 14 different wheat disease conditions.

---

## 🏗️ Model Architecture

### Base Model: MobileNetV2
- **Architecture**: MobileNetV2 (Transfer Learning)
- **Pre-trained Weights**: ImageNet
- **Input Shape**: (224, 224, 3) - RGB images
- **Base Model Layers**: Frozen during initial training
- **Fine-tuning**: Last 50 layers unfrozen for fine-tuning

### Custom Classification Head
1. **Global Average Pooling 2D** - Reduces spatial dimensions
2. **Dense Layer (512 units)** - Fully connected layer
   - Activation: ReLU
   - Kernel Regularizer: L2 (λ = 0.005)
3. **Dropout Layer** - Dropout rate: 0.6 (60% neurons dropped)
4. **Output Layer (14 units)** - Final classification layer
   - Activation: Softmax
   - Classes: 14 wheat disease categories

---

## 🧠 Deep Learning Framework

### TensorFlow & Keras
- **Framework**: TensorFlow 2.x
- **High-level API**: Keras
- **Backend**: TensorFlow/Keras
- **GPU Support**: CUDA-enabled (Tesla T4 GPUs used during training)
- **XLA Compilation**: Enabled for optimization

---

## 📚 Libraries & Technologies Used

### Core Deep Learning Libraries
1. **TensorFlow** (`tensorflow`)
   - Deep learning framework
   - Used for model building, training, and inference

2. **Keras** (included in TensorFlow)
   - High-level neural network API
   - Model building blocks and utilities

### Computer Vision Libraries
3. **NumPy** (`numpy`)
   - Numerical computations
   - Array operations and mathematical functions

4. **OpenCV** (`cv2`) - *Used in Streamlit app*
   - Image processing and preprocessing
   - Color space conversions
   - Image resizing

5. **PIL/Pillow** (`PIL`) - *Used in Streamlit app*
   - Image loading and manipulation
   - Image format support

### Data Processing Libraries
6. **Pandas** (`pandas`)
   - Data manipulation and analysis
   - DataFrame operations
   - Data organization for training

7. **glob** (Python standard library)
   - File path pattern matching
   - Directory traversal

### Machine Learning Utilities
8. **scikit-learn** (`sklearn`)
   - **Classification Report**: Performance metrics
   - **Confusion Matrix**: Model evaluation

### Visualization Libraries
9. **Matplotlib** (`matplotlib.pyplot`)
   - Plotting and visualization
   - Confusion matrix visualization

10. **Seaborn** (`seaborn`)
    - Statistical data visualization
    - Heatmaps for confusion matrix

### Python Standard Libraries
12. **os** - File system operations
13. **random** - Random shuffling of data
14. **collections.Counter** - Counting class distributions

---

## 🎯 Dataset Details

### Dataset Structure
- **Total Classes**: 14 disease categories
- **Training Images**: 11,803 (original), 18,340 (after oversampling)
- **Validation Images**: 280
- **Test Images**: 700
- **Image Size**: 224 × 224 pixels
- **Color Channels**: RGB (3 channels)

### Disease Classes
1. Aphid
2. Black Rust
3. Blast
4. Brown Rust
5. Common Root Rot
6. Fusarium Head Blight
7. Healthy
8. Leaf Blight
9. Mildew
10. Mite
11. Septoria
12. Smut
13. Stem fly
14. Tan spot

### Data Distribution (Before Balancing)
- Smut: 1,310 images
- Brown Rust: 1,271 images
- Septoria: 1,144 images
- Mildew: 1,081 images
- Healthy: 1,000 images
- Aphid: 903 images
- Leaf Blight: 842 images
- Blast: 647 images
- Common Root Rot: 614 images
- Fusarium Head Blight: 611 images
- Mite: 800 images
- Tan spot: 770 images
- Black Rust: 576 images
- Stem fly: 234 images (most imbalanced)

---

## 🔧 Training Techniques

### 1. Data Augmentation
**ImageDataGenerator** parameters:
- **Rescaling**: 1./255 (pixel normalization)
- **Rotation Range**: ±20 degrees
- **Width Shift**: 20% of image width
- **Height Shift**: 20% of image height
- **Shear Range**: 20%
- **Zoom Range**: 20%
- **Horizontal Flip**: Enabled
- **Fill Mode**: 'nearest'

### 2. Class Balancing
- **Method**: Oversampling via image repetition
- **Strategy**: Repeat images to match maximum class size (1,310)
- **Result**: Balanced dataset with 1,310 images per class

### 3. Transfer Learning
- **Phase 1**: Frozen base model (MobileNetV2)
  - Only classification head trained
  - Learning rate: 0.001
  - Epochs: 40
  
- **Phase 2**: Fine-tuning
  - Last 50 layers unfrozen
  - Lower learning rate: 0.0001
  - Additional epochs: 20
  - Total training: 60 epochs

### 4. Learning Rate Scheduling
- **Type**: Cyclic Learning Rate
- **Base LR**: 1e-4
- **Max LR**: 1e-3
- **Step Size**: 2000 steps per cycle
- **Implementation**: Custom cyclic function

### 5. Regularization Techniques
- **L2 Regularization**: Applied to dense layer (λ = 0.005)
- **Dropout**: 60% dropout rate
- **Early Stopping**: Patience = 5 epochs
- **Model Checkpointing**: Saves best model based on validation loss

---

## 🎓 Optimizer & Loss Function

### Optimizer
- **Type**: Adam Optimizer
- **Initial Learning Rate**: 0.001 (frozen phase), 0.0001 (fine-tuning)
- **Adaptive Learning**: Yes (via Learning Rate Scheduler)

### Loss Function
- **Type**: Categorical Cross-Entropy
- **Use Case**: Multi-class classification (14 classes)

### Metrics
- **Primary Metric**: Accuracy
- **Monitoring**: Validation Loss for early stopping

---

## 📊 Model Performance

### Test Results
- **Test Accuracy**: 93% (0.93)
- **Test Loss**: 0.30

### Per-Class Performance
| Disease | Precision | Recall | F1-Score |
|---------|-----------|--------|----------|
| Aphid | 0.92 | 0.96 | 0.94 |
| Black Rust | 0.94 | 0.96 | 0.95 |
| Blast | 0.93 | 1.00 | 0.96 |
| Brown Rust | 0.90 | 0.94 | 0.92 |
| Common Root Rot | 1.00 | 1.00 | 1.00 |
| Fusarium Head Blight | 1.00 | 0.98 | 0.99 |
| Healthy | 0.85 | 0.78 | 0.81 |
| Leaf Blight | 0.89 | 0.80 | 0.84 |
| Mildew | 0.89 | 0.94 | 0.91 |
| Mite | 0.81 | 0.94 | 0.87 |
| Septoria | 0.98 | 0.92 | 0.95 |
| Smut | 1.00 | 0.98 | 0.99 |
| Stem fly | 0.98 | 1.00 | 0.99 |
| Tan spot | 0.93 | 0.80 | 0.86 |

**Macro Average**: Precision: 0.93, Recall: 0.93, F1-Score: 0.93

---

## 💻 Training Environment

### Hardware (Used During Training)
- **GPUs**: 2 × Tesla T4
- **GPU Memory**: 13,942 MB per GPU
- **CUDA**: Enabled
- **cuDNN**: Version 9.0.30
- **Compute Capability**: 7.5

### Platform
- **Platform**: Kaggle (Cloud-based)
- **Python Version**: 3.11
- **Training Time**: ~8-9 hours (40 initial epochs + 20 fine-tuning epochs)
- **Average Step Time**: ~750-800ms per batch
- **Batch Size**: 32 images

---

## 📦 Model Saving

### File Format
- **Format**: HDF5 (.h5)
- **Model File**: `wheats_model.h5`
- **Model File**: `wheats_model.tflite`
- **Checkpoint File**: `best_wheat_model.keras`
- **Note**: HDF5 is a legacy format; Keras format (.keras) is recommended for future use; (.tflite) for building wheatwise application

---

## 🚀 Deployment & Inference If You Wanna Check Model via streamlit

### Web Application
- **Framework**: Streamlit
- **Input**: Image upload (JPG, JPEG, PNG, BMP)
- **Preprocessing**: 
  - Resize to 224×224
  - Normalize pixel values (÷255)
  - RGB conversion if needed
- **Output**: Disease class prediction with confidence scores

### Inference Pipeline
1. Image loading (PIL)
2. Preprocessing (OpenCV)
3. Model prediction (TensorFlow/Keras)
4. Post-processing (NumPy)
5. Results display (Streamlit)

---

## 📋 Dependencies Summary If You Wanna Check model via streamlit

### Required Packages (Streamlit App)
```
streamlit>=1.28.0
pillow>=10.0.0
opencv-python>=4.8.0
```

### Python Standard Libraries Used
- `os` - File system operations
- `random` - Random number generation
- `glob` - File path matching
- `collections` - Counter utility

---

## 🔬 Key Technologies Summary

| Category | Technology |
|----------|------------|
| **Deep Learning Framework** | TensorFlow 2.x, Keras |
| **Neural Network Architecture** | MobileNetV2 (Transfer Learning) |
| **Computer Vision** | OpenCV, PIL/Pillow |
| **Data Processing** | NumPy, Pandas |
| **Machine Learning Utilities** | scikit-learn |
| **Visualization** | Matplotlib, Seaborn |
| **Web Framework** | Streamlit |
| **GPU Acceleration** | CUDA, cuDNN |
| **Optimization** | XLA Compilation |

---

## 🎯 Key Features

1. **Transfer Learning**: Leverages pre-trained MobileNetV2
2. **Data Augmentation**: Improves model generalization
3. **Class Balancing**: Handles imbalanced dataset
4. **Fine-tuning**: Two-phase training approach
5. **Regularization**: L2 regularization + Dropout
6. **Learning Rate Scheduling**: Cyclic learning rate
7. **Early Stopping**: Prevents overfitting
8. **Model Checkpointing**: Saves best models
9. **Comprehensive Evaluation**: Classification report + confusion matrix

---

## 📝 Notes

- Model was trained on Kaggle platform with GPU acceleration
- Training uses ImageNet pre-trained weights
- HDF5 format is used for model saving (legacy format)
- Model achieves excellent performance across most disease classes
- Overall model accuracy: 93% on test set

---

*Generated: 2024*
*Model Version: 1.0*
*Test Accuracy: 93%*

