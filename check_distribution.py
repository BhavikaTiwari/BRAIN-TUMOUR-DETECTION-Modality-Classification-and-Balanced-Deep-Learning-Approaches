import os

DATASET_PATH = "D:/brain tumor project/Processed_Dataset"

for category in os.listdir(DATASET_PATH):
    category_path = os.path.join(DATASET_PATH, category)
    num_images = len(os.listdir(category_path))
    print(f"{category}: {num_images} images")
