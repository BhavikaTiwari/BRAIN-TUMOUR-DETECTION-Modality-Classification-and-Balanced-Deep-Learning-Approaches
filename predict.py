import tensorflow as tf
import numpy as np
import cv2
import os
import json

MODEL_PATH = r"D:\brain tumor project\brain_tumor_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)

CLASS_INDICES_PATH = r"D:\brain tumor project\class_indices.json"

if not os.path.exists(CLASS_INDICES_PATH):
    raise FileNotFoundError(f"❌ Class indices file not found: {CLASS_INDICES_PATH}. Recreate it from training.")

with open(CLASS_INDICES_PATH, "r") as f:
    class_indices = json.load(f)

class_labels = {v: k for k, v in class_indices.items()}

# Image settings
IMG_SIZE = (224, 224)
TEST_IMAGES_PATH = r"D:\brain tumor project\test_images"

# Get all test images
image_files = [f for f in os.listdir(TEST_IMAGES_PATH) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

if not image_files:
    raise FileNotFoundError(f"❌ No valid images found in {TEST_IMAGES_PATH}. Add test images and try again.")

for image_file in image_files:
    image_path = os.path.join(TEST_IMAGES_PATH, image_file)
    print(f"\n🔍 Processing: {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Skipping {image_file}, failed to load.")
        continue

    image = cv2.resize(image, IMG_SIZE)
    image = image / 255.0  # Normalize
    image = np.expand_dims(image, axis=0)  # Add batch dimension

    # Make prediction
    predictions = model.predict(image)
    predicted_class = np.argmax(predictions, axis=1)[0]
    confidence = predictions[0][predicted_class]

    print(f"✅ Predicted class: {class_labels.get(predicted_class, 'Unknown')} ({confidence:.4f} confidence)")
