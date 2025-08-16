import json
import os

DATASET_PATH = "D:/brain tumor project/Dataset"

class_names = sorted(os.listdir(DATASET_PATH))  
class_indices = {class_name: idx for idx, class_name in enumerate(class_names)}

CLASS_INDICES_PATH = "D:/brain tumor project/class_indices.json"
with open(CLASS_INDICES_PATH, "w") as f:
    json.dump(class_indices, f)

print("✅ Class indices generated and saved!")
