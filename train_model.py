import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
import os
import numpy as np

DATASET_PATH = "D:/brain tumor project/Processed_Dataset"

# Image size & batch size
IMG_SIZE = (224, 224)  # ResNet-50 requires 224x224 images
BATCH_SIZE = 32

# Data Augmentation & Loading
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,  # 80-20 train-validation split very imp
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

train_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

val_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

# **Handling Class Imbalance using Class Weights below[ we have just multplied the images that were less]**
class_counts = {
    "CT_Healthy": 2300,
    "CT_Tumor": 2318,
    "MRI_Healthy": 2000,
    "MRI_Tumor_Glioma": 672,
    "MRI_Tumor_Meningioma": 1112,
    "MRI_Tumor_Pituitary": 629
}

total_samples = sum(class_counts.values())
class_weights = {i: total_samples / (len(class_counts) * count) for i, count in enumerate(class_counts.values())}

# **Load ResNet-50 model (pretrained on ImageNet)**
base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))

# Unfreeze last few layers for fine-tuning this helps us with class imbalance and accuracy issues
for layer in base_model.layers[-10:]:  
    layer.trainable = True  

# **Added custom layers**
x = Flatten()(base_model.output)
x = Dense(512, activation="relu")(x)
x = Dropout(0.3)(x)  # Dropout to prevent overfitting
x = Dense(256, activation="relu")(x)
output_layer = Dense(len(train_generator.class_indices), activation="softmax")(x)  

model = Model(inputs=base_model.input, outputs=output_layer)  
model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

# **Callbacks**
reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1)
early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1)

# **Train the model**
EPOCHS = 20  # Increased epochs
model.fit(train_generator, validation_data=val_generator, epochs=EPOCHS, class_weight=class_weights, callbacks=[reduce_lr, early_stop])

# Saved trained model in  new Keras as well as .h5 
model.save("D:/brain tumor project/brain_tumor_model.keras")

print("🔥 Model training completed and saved as 'brain_tumor_model.keras'! 🚀")
