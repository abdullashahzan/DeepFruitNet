# 🍎🍌🍊 DeepFruitNet – Deep Learning for Fruit Recognition

## 📌 Overview

DeepFruitNet is a Convolutional Neural Network (CNN) built with TensorFlow that can automatically classify fruit images (apples, bananas, and oranges) with high accuracy. The project demonstrates the end-to-end machine learning workflow — from data preprocessing and model design to training, validation, and prediction visualization.

It demonstrates how to build, train, and evaluate a **Convolutional Neural Network (CNN)** to classify images of fruits using **TensorFlow & Keras**.

The dataset is divided into **training, validation, and test sets**, and the model is trained on small 32x32 RGB fruit images. After training, the model can correctly classify unseen fruit images.

The goal of this project is to showcase:

* Data preprocessing & visualization
* Building and training a CNN
* Model evaluation and predictions
* Practical machine learning workflow

This project not only highlights computer vision fundamentals but also serves as a foundation for deploying lightweight models (e.g., TensorFlow Lite) on mobile and edge devices for real-world applications like smart farming, retail automation, and food quality inspection.

---

## 🗂️ Dataset

The dataset is a collection of fruit images categorized into:

* **Train set** → used to train the model
* **Validation set** → used to tune hyperparameters and avoid overfitting
* **Test set** → used for final evaluation of the trained model

Dataset source: [fruits.zip](https://bitbucket.org/ishaanjav/code-and-deploy-custom-tensorflow-lite-model/raw/a4febbfee178324b2083e322cdead7465d6fdf95/fruits.zip)

The dataset structure:

```
fruits/
│── train/
│    ├── apple/
│    ├── banana/
│    └── orange/
│── validation/
│    ├── apple/
│    ├── banana/
│    └── orange/
│── test/
     ├── apple/
     ├── banana/
     └── orange/
```

---

## ⚙️ Installation & Setup

1. Clone or download this repository

   ```bash
   git clone https://github.com/abdullashahzan/DeepFruitNet.git
   cd fruit-classification
   ```
2. Download and extract the dataset:

   ```bash
   !wget https://bitbucket.org/ishaanjav/code-and-deploy-custom-tensorflow-lite-model/raw/a4febbfee178324b2083e322cdead7465d6fdf95/fruits.zip
   !unzip fruits.zip
   ```
3. Install dependencies:

   ```bash
   pip install tensorflow matplotlib numpy
   ```

---

## 🧠 Model Architecture

The CNN model consists of:

* **Rescaling Layer** → Normalizes pixel values (0–255) → (0–1)
* **Conv2D + MaxPooling Layers (x3)** → Extracts features from fruit images
* **Flatten Layer** → Converts 2D feature maps into 1D vector
* **Dense Layer (128 units, ReLU)** → Learns abstract features
* **Dense Layer (3 units)** → Output layer with logits for 3 fruit classes

### Model Summary

```
Rescaling → Conv2D(32, 3x3) → MaxPooling2D
          → Conv2D(32, 3x3) → MaxPooling2D
          → Conv2D(32, 3x3) → MaxPooling2D
          → Flatten → Dense(128, ReLU)
          → Dense(3, Logits)
```

Optimizer: **Adam**
Loss Function: **SparseCategoricalCrossentropy (from\_logits=True)**
Metrics: **Accuracy**

---

## 🚀 Training

The model is trained on the **training dataset** and validated on the **validation dataset**:

```python
model.fit(
    train_ds,
    validation_data = val_ds,
    epochs = 10
)
```

You can adjust:

* `epochs` (default = 10)
* `batch_size` (default = 20)
* `image_size` (default = 32x32)

---

## 📊 Results & Predictions

The trained model achieves good accuracy in distinguishing between apples, bananas, and oranges.

Below is an example prediction visualization:

```python
for images, labels in test_ds.take(1):
    classifications = model(images)
    for i in range(9):
        plt.imshow(images[i].numpy().astype("uint8"))
        index = np.argmax(classifications[i])
        plt.title(f"Pred: {class_names[index]} | Real: {class_names[labels[i]]}")
        plt.show()
```

✅ Output shows predicted labels vs. real labels for test images.

---

## 📸 Model Predictions

Below are sample predictions from **DeepFruitNet** on the test dataset.

<p align="center">
  <img src="https://i.imgur.com/J0uXmUv.png" alt="Sample Predictions" width="600"/>
  <img src="https://i.imgur.com/Xv9BAyQ.png" alt="Sample Predictions" width="600"/>
</p>  

Each subplot shows:

* **Pred** → Model’s predicted label
* **Real** → Ground truth label

✅ Correct predictions confirm that the CNN is learning fruit features effectively.
❌ Wrong predictions highlight areas where improvements (e.g., data augmentation, more epochs) may help.

---

## 🎯 Key Learnings

* Implemented **CNNs for image classification**
* Understood **data preprocessing & augmentation workflow**
* Learned how to **train, validate, and test** a TensorFlow model
* Visualized predictions to confirm model performance

---

## 🔮 Future Improvements

* Add **data augmentation** for robustness
* Use **Dropout layers** to reduce overfitting
* Experiment with **transfer learning (e.g., MobileNet, EfficientNet)**
* Convert to **TensorFlow Lite** for deployment on mobile/edge devices

---

## 👨‍💻 Author

**Abdulla Shahzan**  
📧 [abdullashahzan@gmail.com](mailto:abdullashahzan@gmail.com) | 🌐 [github.com/abdullashahzan](https://github.com/abdullashahzan)


---
