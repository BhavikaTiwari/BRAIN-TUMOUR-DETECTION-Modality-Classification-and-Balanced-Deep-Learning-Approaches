import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

model_path = "D:/brain tumor project/brain_tumor_model.h5"
model = tf.keras.models.load_model(model_path)


test_folder = "D:/brain tumor project/test_images"

test_images = [f for f in os.listdir(test_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

class_labels = ["ct_healthy", "ct_tumor", "mri_healthy", "mri_glioma", "mri_meningioma", "mri_pituitary"]

for img_name in test_images:
    img_path = os.path.join(test_folder, img_name)

    img = image.load_img(img_path, target_size=(224, 224))  # Resizing to match model input
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array /= 255.0  # Normalize

    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions)  # Get class index

    print(f"Image: {img_name} → Predicted Class: {class_labels[predicted_class]}")
