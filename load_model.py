# Load necessary libraries
import numpy as np
from tensorflow.keras.models import load_model
import cv2
import os
from sklearn.metrics import classification_report, confusion_matrix

# Define class labels
class_labels = ['CT_Healthy', 'CT_Tumor', 'MRI_Healthy', 'MRI_Tumor_Glioma', 'MRI_Tumor_Meningioma', 'MRI_Tumor_Pituitary']

# Load the trained model
model = load_model('brain_tumor_model.h5')

# Function to preprocess images
def preprocess_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))  # Resize to match model input
    img = img / 255.0  # Normalize
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    return img

# Path to test images
test_image_dir = "D:/brain tumor project/test_images"
test_images = os.listdir(test_image_dir)

# Initialize lists to store labels
true_labels = []  # Actual labels
predicted_labels = []  # Model predictions

# Manually define true labels (replace with actual labels)
true_label_mapping = {
    "ct_healthy1.jpg": "CT_Healthy",
    "ct_tumor1.jpg": "CT_Tumor",
    "mri_healthy1.jpg": "MRI_Healthy",
    "mri_glioma1.jpg": "MRI_Tumor_Glioma",
    "mri_meningioma1.jpg": "MRI_Tumor_Meningioma",
    "mri_pituitary1.jpg": "MRI_Tumor_Pituitary"
}

# Loop through test images
for img_name in test_images:
    img_path = os.path.join(test_image_dir, img_name)
    img = preprocess_image(img_path)  # Preprocess image
    
    prediction = model.predict(img)  # Get model prediction
    predicted_class = class_labels[np.argmax(prediction)]  # Convert to label
    
    # Append predicted label
    predicted_labels.append(predicted_class)

    # Append true label from mapping (if available)
    if img_name in true_label_mapping:
        true_labels.append(true_label_mapping[img_name])
    else:
        print(f"Warning: No true label found for {img_name}, skipping it.")

    print(f"Image: {img_name} --> Predicted: {predicted_class}")

# Ensure both lists have the same length before evaluation
if len(true_labels) == len(predicted_labels):
    # Classification Report
    print("Classification Report:\n", classification_report(true_labels, predicted_labels, labels=class_labels))

    # Confusion Matrix
    print("Confusion Matrix:\n", confusion_matrix(true_labels, predicted_labels, labels=class_labels))
else:
    print("Error: Mismatch between true and predicted labels count!")
