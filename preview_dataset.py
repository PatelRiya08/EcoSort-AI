
from pathlib import Path
from PIL import Image, UnidentifiedImageError
import matplotlib.pyplot as plt
import random

DATASET_PATH = Path("dataset/E-Tadweer Image Dataset (ETID)")

categories = [
    "Battery", "Cable", "Keyboard",
    "Laptop", "Mobile", "Mouse", "PCB"
]

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

fig, axes = plt.subplots(1, 7, figsize=(20, 5))

for col, category in enumerate(categories):

    # Search through all nested folders
    samples = [
        file for file in DATASET_PATH.rglob("*")
        if file.is_file()
        and file.parent.name == category
        and file.suffix.lower() in image_extensions
        and not file.name.startswith("._")
        and "__MACOSX" not in file.parts
    ]

    if not samples:
        axes[col].set_title(category)
        axes[col].text(0.5, 0.5, "No images found",
                       ha="center", va="center")
        axes[col].axis("off")
        continue

    image_path = random.choice(samples)

    try:
        with Image.open(image_path) as img:
            image = img.convert("RGB")

        axes[col].imshow(image)
        axes[col].set_title(category)
        axes[col].axis("off")

    except (UnidentifiedImageError, OSError):
        axes[col].set_title(category)
        axes[col].text(0.5, 0.5, "Invalid image",
                       ha="center", va="center")
        axes[col].axis("off")

plt.tight_layout()
plt.show()
