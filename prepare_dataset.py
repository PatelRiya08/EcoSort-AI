
from pathlib import Path
from collections import Counter
from sklearn.model_selection import train_test_split
import shutil

DATASET_PATH = Path("dataset/E-Tadweer Image Dataset (ETID)")
OUTPUT_PATH = Path("dataset_split")

CATEGORIES = [
    "Battery", "Cable", "Keyboard",
    "Laptop", "Mobile", "Mouse", "PCB"
]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

if OUTPUT_PATH.exists():
    raise SystemExit(
        "dataset_split already exists. Stop to avoid overwriting files."
    )

OUTPUT_PATH.mkdir(parents=True)

total = 0

for category in CATEGORIES:

    # Find the actual category folder, excluding macOS metadata
    folders = [
        p for p in DATASET_PATH.rglob(category)
        if p.is_dir()
        and p.name == category
        and "__MACOSX" not in p.parts
    ]

    if not folders:
        raise SystemExit(f"Folder not found: {category}")

    source_folder = max(
        folders,
        key=lambda p: sum(
            f.is_file() and f.suffix.lower() in EXTENSIONS
            and not f.name.startswith("._")
            for f in p.iterdir()
        )
    )

    images = [
        f for f in source_folder.iterdir()
        if f.is_file()
        and f.suffix.lower() in EXTENSIONS
        and not f.name.startswith("._")
    ]

    if len(images) < 3:
        raise SystemExit(f"Not enough images in {category}")

    train, remaining = train_test_split(
        images,
        test_size=0.30,
        random_state=42
    )

    validation, test = train_test_split(
        remaining,
        test_size=0.50,
        random_state=42
    )

    for split_name, files in [
        ("train", train),
        ("validation", validation),
        ("test", test)
    ]:
        destination = OUTPUT_PATH / split_name / category
        destination.mkdir(parents=True, exist_ok=True)

        for file in files:
            shutil.copy2(file, destination / file.name)

    total += len(images)

    print(
        f"{category}: Train={len(train)}, "
        f"Validation={len(validation)}, Test={len(test)}"
    )

print("\n========== DATASET SPLIT COMPLETE ==========")
print("Total images copied:", total)
print("Output folder:", OUTPUT_PATH.resolve())
