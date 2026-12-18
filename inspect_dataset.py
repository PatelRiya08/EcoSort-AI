
from pathlib import Path
from collections import Counter

DATASET_PATH = Path("dataset/E-Tadweer Image Dataset (ETID)")

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

if not DATASET_PATH.exists():
    print("Dataset folder not found!")
    print("Current path:", DATASET_PATH.resolve())

else:
    images = [
        file for file in DATASET_PATH.rglob("*")
        if file.is_file() and file.suffix.lower() in image_extensions
    ]

    print("\n========== E-WASTE DATASET REPORT ==========")
    print("Total images:", len(images))

    category_counts = Counter(
        file.parent.name for file in images
    )

    print("\nImages in each folder:")
    for category, count in sorted(category_counts.items()):
        print(f"{category}: {count} images")

    print("\n============================================")
