# 🌱 Plant Disease Detection Using CNN

A deep learning-based image classification project that identifies plant diseases from leaf images using a custom-built Convolutional Neural Network (CNN).

## 📌 Project Overview

Plant diseases can significantly affect agricultural productivity. This project aims to identify plant diseases by analyzing images of plant leaves using deep learning.

A custom CNN model was developed and trained on the PlantVillage dataset to classify leaf images into 38 different plant disease categories.

The model learns visual patterns such as leaf discoloration, spots, and disease-related texture variations to distinguish between different classes.

## 🎯 Objectives

- Develop a CNN model for plant disease classification.
- Classify plant leaf images into 38 categories.
- Apply image preprocessing and data augmentation.
- Improve model generalization using regularization and training callbacks.
- Evaluate performance using classification metrics and a confusion matrix.

## 🗂️ Dataset

**Dataset:** PlantVillage Dataset

**Source:** [PlantVillage Dataset – Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)

- 38 classification categories.
- RGB leaf images.
- Input image dimensions: 224 × 224.

### Dataset Splitting

The dataset was divided using `split-folders`:

| Dataset | Split |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

Random seed: `123`

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Split-Folders
- Google Colab
- Kaggle API

## 🧠 Model Architecture

A custom CNN architecture was developed using four convolutional blocks.

### Architecture Components

1. **Convolutional Layers:** Extract visual features from leaf images.
2. **ReLU Activation:** Introduce non-linearity.
3. **Max Pooling:** Reduce spatial dimensions.
4. **Batch Normalization:** Stabilize training.
5. **Global Average Pooling:** Reduce feature maps into compact representations.
6. **Dense Layers:** Learn high-level classification patterns.
7. **Dropout:** Reduce overfitting.
8. **Softmax Output:** Predict probabilities across 38 classes.

### Training Configuration

| Parameter | Value |
|---|---|
| Image Size | 224 × 224 |
| Batch Size | 32 |
| Maximum Epochs | 20 |
| Optimizer | Adam |
| Initial Learning Rate | 0.0001 |
| Loss Function | Categorical Crossentropy |
| Output Activation | Softmax |

### Data Augmentation

Applied to training images:

- Random horizontal and vertical flipping.
- Random rotation (0.2).
- Random zoom (0.2).
- Random contrast (0.2).

### Training Callbacks

- **EarlyStopping:** Monitors validation accuracy and restores the best weights.
- **ModelCheckpoint:** Saves the model with the best validation accuracy.
- **ReduceLROnPlateau:** Reduces the learning rate when validation loss stops improving.

## 📊 Model Performance

The model was trained for up to 20 epochs, with the best validation accuracy achieved during training at epoch 15.

### Training Results

| Metric | Result |
|---|---:|
| Training Accuracy (Epoch 15) | 96.91% |
| Training Loss (Epoch 15) | 0.0944 |
| Validation Accuracy (Best) | 90.25% |
| Validation Loss (Best) | 0.3351 |

### Test Results

| Metric | Result |
|---|---:|
| Test Accuracy | 90.38% |
| Test Loss | 0.3456 |

The model achieved approximately **90.38% test accuracy** across the 38 classification categories.

### Model Evaluation

The following evaluation techniques were implemented:

- Training, validation and testing accuracy.
- Training, validation and testing loss.
- Classification report.
- Confusion matrix.
- Predicted versus actual class comparison.

## 🔄 Project Workflow

1. Download the PlantVillage dataset using the Kaggle API.
2. Extract and organize the image dataset.
3. Split the dataset into training, validation and testing subsets.
4. Resize images to 224 × 224 pixels.
5. Normalize pixel values between 0 and 1.
6. Apply data augmentation to training images.
7. Build a custom CNN architecture.
8. Compile and train the model using Adam optimizer.
9. Apply callbacks to improve training.
10. Save the best-performing model.
11. Evaluate the model on the test dataset.
12. Generate classification reports and a confusion matrix.

## 💾 Model Saving

The trained model was saved in Keras format:

`best_model.keras`

The saved model can be loaded using:

```python
from tensorflow import keras

model = keras.models.load_model("best_model.keras")
```

## 🚀 Future Improvements

- Experiment with transfer learning architectures such as MobileNetV2, EfficientNetB0 and ResNet50.
- Improve generalization using real-world field images.
- Develop a web application for uploading leaf images and receiving predictions.
- Integrate disease information and possible treatment recommendations.
- Optimize the model for mobile deployment.

## ⚠️ Limitations

- The model was trained using the PlantVillage dataset, which primarily contains controlled-background leaf images.
- Performance on real-world agricultural images may differ.
- Predictions should not be treated as a substitute for professional agricultural diagnosis.

## 👨‍💻 Author

**Manoj G**

Developed as a deep learning project to explore CNN-based image classification and practical applications of AI in agriculture.
