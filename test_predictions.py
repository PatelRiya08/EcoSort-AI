
import tensorflow as tf
import numpy as np
import json
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "e_waste_mobilenetv2.keras"
CLASS_FILE = BASE_DIR / "model" / "class_names.json"
TEST_DIR = BASE_DIR / "dataset_split" / "test"

# Load model
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# Load class names
with open(CLASS_FILE, "r") as f:
    class_names = json.load(f)

print("Categories:", class_names)
print("Model output:", model.output_shape)

# Supported image extensions
extensions = {".jpg", ".jpeg", ".png", ".bmp"}

print("\n========== DIRECT MODEL TEST ==========\n")

for actual_class in class_names:

    folder = TEST_DIR / actual_class

    images = [
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    ]

    if not images:
        print(f"No images found for {actual_class}")
        continue

    image_path = images[0]

    # Load image without scaling or normalization
    image = tf.keras.utils.load_img(
        image_path,
        target_size=(160, 160),
        color_mode="rgb"
    )

    image_array = tf.keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)

    # Model already contains MobileNetV2 preprocessing
    probabilities = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_index]

    print("Actual category:", actual_class)
    print("Predicted category:", predicted_class)
    print("Confidence:", round(float(probabilities[predicted_index]) * 100, 2), "%")

    print("All probabilities:")

    for name, score in zip(class_names, probabilities):
        print(f"  {name}: {score * 100:.2f}%")

    print("-" * 45)
