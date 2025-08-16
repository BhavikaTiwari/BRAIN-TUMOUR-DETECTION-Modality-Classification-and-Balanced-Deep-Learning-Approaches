import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Define paths
input_dir = "D:/brain tumor project/Dataset"  # Original dataset location
output_dir = "D:/brain tumor project/Processed_Dataset"  # Processed dataset location
img_size = (224, 224)  # Resizing size

# Augmentation settings (INCREASED AUGMENTATION)
augmentor = ImageDataGenerator(
    rotation_range=30,  # Increased rotation for more variety
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,  # Added shear transformation
    zoom_range=0.3,  # Increased zoom for more variance
    horizontal_flip=True,
    brightness_range=[0.7, 1.3]
)

# Ensure output directory exists
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# List of MRI tumor categories to augment
mri_tumor_types = ["MRI_Glioma", "MRI_Meningioma", "MRI_Pituitary"]

# Process each category
for category in os.listdir(input_dir):
    category_path = os.path.join(input_dir, category)
    save_path = os.path.join(output_dir, category)

    if not os.path.exists(save_path):
        os.makedirs(save_path)

    images = os.listdir(category_path)
    for img_name in images:
        img_path = os.path.join(category_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue  # Skip unreadable images

        img = cv2.resize(img, img_size)  # Resize
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB
        img = img / 255.0  # Normalize

        # Save original image
        save_img_path = os.path.join(save_path, img_name)
        cv2.imwrite(save_img_path, (img * 255).astype(np.uint8))

        # Apply augmentation only for MRI tumor images
        if category in mri_tumor_types:
            img = np.expand_dims(img, axis=0)  # Add batch dimension
            aug_iter = augmentor.flow(img, batch_size=1)

            # Generate **10 new augmented images** per original
            for i in range(10):
                aug_img = next(aug_iter)[0]  # Get augmented image
                aug_save_path = os.path.join(save_path, f"aug_{i}_{img_name}")
                cv2.imwrite(aug_save_path, (aug_img * 255).astype(np.uint8))

print("✅ Preprocessing & Augmentation complete! Check 'Processed_Dataset/' folder.")
