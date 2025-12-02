# Install Kaggle
!pip install kaggle

# Make Kaggle config folder
!mkdir -p ~/.kaggle

# Write your kaggle.json directly
import json
kaggle_json = {
    "username":"manojgkaggle8105",
    "key":"33f139468ee69cac9138c0bfe40067f6"
}
with open('/root/.kaggle/kaggle.json', 'w') as f:
    json.dump(kaggle_json, f)

# Set permission
!chmod 600 /root/.kaggle/kaggle.json


# Download dataset
!kaggle datasets download -d abdallahalidev/plantvillage-dataset -p /content/

# Unzip it
!unzip -q /content/plantvillage-dataset.zip -d /content/PlantVillage/


!pip install split-folders

import os

print(os.listdir("/content/"))

print(os.listdir("/content/PlantVillage/plantvillage dataset/color"))



import os

# Rename folder to remove space
# os.rename("/content/PlantVillage/plantvillage",
#           "/content/PlantVillage/plantvillage_dataset")

os.rename("/content/PlantVillage/plantvillage dataset",
           "/content/PlantVillage/plantvillage_dataset")

# Updated path to color images

# Updated path to color images
DATA_DIR = "/content/PlantVillage/plantvillage_dataset/color"
print("New data path:", DATA_DIR)


import splitfolders
import os

# Original data path
DATA_DIR = "/content/PlantVillage/plantvillage_dataset/color"

# Verify that folder exists
if not os.path.exists(DATA_DIR):
    raise ValueError(f"Folder does not exist: {DATA_DIR}")
else:
    print(f"Folder exists: {DATA_DIR}")

# Split data into 70% train, 15% val, 15% test
splitfolders.ratio(
    DATA_DIR,
    output="/content/PlantVillage_split",
    seed=123,
    ratio=(.7, .15, .15),
    move=False  # Keep original data safe
)

print("Data split completed!")

# Verify folder structure
print("Top-level folders:", os.listdir("/content/PlantVillage_split"))
print("Train classes:", os.listdir("/content/PlantVillage_split/train")[:10])
print("Validation classes:", os.listdir("/content/PlantVillage_split/val")[:10])
print("Test classes:", os.listdir("/content/PlantVillage_split/test")[:10])


import tensorflow as tf
from tensorflow.keras import layers

# Paths to split dataset
TRAIN_DIR = "/content/PlantVillage_split/train"
VAL_DIR   = "/content/PlantVillage_split/val"
TEST_DIR  = "/content/PlantVillage_split/test"

# Hyperparameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

# -----------------------------
# 1️⃣ Load datasets from folders
# -----------------------------
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    label_mode='categorical'
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    label_mode='categorical'
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    label_mode='categorical'
)

# -----------------------------
# 2️⃣ Normalize pixel values (0-1)
# -----------------------------
normalization_layer = layers.Rescaling(1./255)

train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds   = val_ds.map(lambda x, y: (normalization_layer(x), y))
test_ds  = test_ds.map(lambda x, y: (normalization_layer(x), y))

# -----------------------------
# 3️⃣ Data Augmentation (train only)
# -----------------------------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2)
])

train_ds = train_ds.map(lambda x, y: (data_augmentation(x), y))

# -----------------------------
# 4️⃣ Prefetch for performance
# -----------------------------
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds   = val_ds.prefetch(buffer_size=AUTOTUNE)
test_ds  = test_ds.prefetch(buffer_size=AUTOTUNE)

# -----------------------------
# 5️⃣ Check
# -----------------------------
print("Number of batches:")
print("Train:", tf.data.experimental.cardinality(train_ds).numpy())
print("Validation:", tf.data.experimental.cardinality(val_ds).numpy())
print("Test:", tf.data.experimental.cardinality(test_ds).numpy())




# Recreate dataset just to get class names
train_dir = "/content/PlantVillage_split/train"

temp_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=(224, 224),
    batch_size=32
)

# Extract class names
class_names = temp_ds.class_names
print("Number of classes:", len(class_names))
print("Class names:", class_names)



train_ds

for x, y in train_ds:
    print(x,x.shape)
    print(y,y.shape)

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam

# Model Initialization
model = Sequential()

### 🧩 Convolutional Block 1
model.add(Conv2D(32, 3, padding='same', activation='relu', input_shape=(224, 224, 3)))
model.add(Conv2D(32, 3, padding='same', activation='relu'))
model.add(MaxPooling2D(2, 2))
model.add(BatchNormalization())

### 🧩 Convolutional Block 2
model.add(Conv2D(64, 3, padding='same', activation='relu'))
model.add(Conv2D(64, 3, padding='same', activation='relu'))
model.add(MaxPooling2D(2, 2))
model.add(BatchNormalization())

### 🧩 Convolutional Block 3
model.add(Conv2D(128, 3, padding='same', activation='relu'))
model.add(Conv2D(128, 3, padding='same', activation='relu'))
model.add(MaxPooling2D(2, 2))
model.add(BatchNormalization())

### 🧩 Convolutional Block 4
model.add(Conv2D(256, 3, padding='same', activation='relu'))
model.add(Conv2D(256, 3, padding='same', activation='relu'))
model.add(MaxPooling2D(2, 2))
model.add(BatchNormalization())

### 🧩 Global Average Pooling instead of Flatten
from tensorflow.keras.layers import GlobalAveragePooling2D

model.add(GlobalAveragePooling2D())

### 🧩 Fully Connected Layers (much smaller now)
model.add(Dense(512, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(256, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(len(class_names), activation='softmax'))  # Output layer

### 🧩 Compile the Model
optimizer = Adam(learning_rate=0.0001)
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

model.summary()

		# ○ Transfer Learning (recommended):
		# 	§ Pretrained models: ResNet50, EfficientNetB0, MobileNetV2
		# 	§ Replace final classification layers with your number of classes

#-------------model training--------------

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# -----------------------------
# Callbacks
# -----------------------------
early_stop = EarlyStopping(monitor='val_accuracy',
                           patience=5,
                           restore_best_weights=True,
                           verbose=1)

checkpoint = ModelCheckpoint('best_model.h5',
                             monitor='val_accuracy',
                             save_best_only=True,
                             verbose=1)

reduce_lr = ReduceLROnPlateau(monitor='val_loss',
                              factor=0.5,
                              patience=3,
                              min_lr=1e-7,
                              verbose=1)



# -----------------------------
# Training Parameters
# -----------------------------
EPOCHS = 20

# -----------------------------
# Train the Model
# -----------------------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stop, checkpoint, reduce_lr]
)

from tensorflow.keras.models import load_model
model = load_model('best_model.h5')


from google.colab import files
files.download('best_model.h5')


from google.colab import drive
drive.mount('/content/drive')
!cp best_model.h5 /content/drive/MyDrive/


from google.colab import drive
drive.mount('/content/drive')

from google.colab import files
uploaded = files.upload()


from google.colab import drive
drive.mount('/content/drive')


from tensorflow.keras.models import load_model

# Adjust the path based on your Drive structure
model_path = '/content/drive/MyDrive/best_model.h5'
model = load_model(model_path)


# Save in the modern Keras format
model.save('/content/drive/MyDrive/best_model.keras')


from tensorflow import keras

# Load the saved model
loaded_model = keras.models.load_model('/content/drive/MyDrive/best_model.keras')

# Display the model summary
loaded_model.summary()

import tensorflow as tf
from tensorflow.keras import layers

# Paths to split dataset
TRAIN_DIR = "/content/PlantVillage_split/train"
VAL_DIR   = "/content/PlantVillage_split/val"
TEST_DIR  = "/content/PlantVillage_split/test"

# Hyperparameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

# -----------------------------
# 1️⃣ Load datasets from folders
# -----------------------------
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    label_mode='categorical'
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    label_mode='categorical'
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    label_mode='categorical'
)

# -----------------------------
# 2️⃣ Normalize pixel values (0-1)
# -----------------------------
normalization_layer = layers.Rescaling(1./255)

train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds   = val_ds.map(lambda x, y: (normalization_layer(x), y))
test_ds  = test_ds.map(lambda x, y: (normalization_layer(x), y))

# -----------------------------
# 3️⃣ Data Augmentation (train only)
# -----------------------------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2)
])

train_ds = train_ds.map(lambda x, y: (data_augmentation(x), y))

# -----------------------------
# 4️⃣ Prefetch for performance
# -----------------------------
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds   = val_ds.prefetch(buffer_size=AUTOTUNE)
test_ds  = test_ds.prefetch(buffer_size=AUTOTUNE)

#model evaluvation
# train_loss, train_acc = model.evaluate(train_ds)
# val_loss, val_acc = model.evaluate(val_ds)
# test_loss, test_acc = model.evaluate(test_ds)


# Evaluate on training dataset
train_loss, train_acc = loaded_model.evaluate(train_ds)
print(f"Train Loss: {train_loss}, Train Accuracy: {train_acc}")

# Evaluate on validation dataset
val_loss, val_acc = loaded_model.evaluate(val_ds)
print(f"Validation Loss: {val_loss}, Validation Accuracy: {val_acc}")

# Evaluate on test dataset
test_loss, test_acc = loaded_model.evaluate(test_ds)
print(f"Test Loss: {test_loss}, Test Accuracy: {test_acc}")


# ✅ Get predictions
y_pred = loaded_model.predict(test_ds)
# y_pred_labels = np.argmax(y_pred, axis=1)
y_pred,y_pred.shape

predicte_cat=tf.argmax(y_pred,axis=1)
predicte_cat

true_cat=tf.concat([y for x,y in test_ds],axis=0)
true_cat


# Recreate dataset just to get class names
train_dir = "/content/PlantVillage_split/train"

temp_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=(224, 224),
    batch_size=32
)

# Extract class names
class_names = temp_ds.class_names
print("Number of classes:", len(class_names))
print("Class names:", class_names)


y_true=tf.argmax(true_cat,axis=1)
y_true

from sklearn.metrics import classification_report

print(classification_report(y_true,predicte_cat,target_names=class_names))

#confusion matrix
cm=tf.math.confusion_matrix(y_true,predicte_cat)
cm

#confusion matrix visuakization
import seaborn as sns
sns.heatmap(cm)